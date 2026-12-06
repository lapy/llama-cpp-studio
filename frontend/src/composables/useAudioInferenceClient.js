import { sessionFetch } from '@/api/sessionFetch.js'
import {
  audioContract,
  audioStreamEnvelopeFields,
  audioStreamOperation,
  audioTaskEnvelopeFields,
  audioTaskRequestPath,
  audioTaskStreamRequestPath,
} from '@/composables/useAudioContract.js'

/**
 * Audio inference through the Studio origin. Studio handles transport and
 * format compatibility; audio.cpp owns request semantics and model behavior.
 *
 * Route/endpoint/defaults-key facts come from the composed integration
 * contract (``useAudioContract``), and generic execution is the only execution
 * mode: every task posts the upstream ``tasks/run`` envelope, and streaming
 * uses ``POST /v1/tasks/stream``. The only literal kept here is the UI
 * task→tab presentation map at the bottom, which is not a transport route.
 */

/** Absolute Studio-origin URL for a browser-safe management path. */
function studioRequestUrl(path) {
  const value = String(path || '')
  if (/^https?:\/\//i.test(value)) return value
  const origin =
    typeof window !== 'undefined' && window.location?.origin ? window.location.origin : ''
  return `${origin}${value.startsWith('/') ? value : `/${value}`}`
}

/**
 * Enforce the contract mode this client implements. A payload that omits
 * ``execution`` is an unavailable contract, never a cue to guess a specialized
 * speech/transcription route.
 */
function requireGenericExecution(action) {
  const execution = String(audioContract.value?.execution || '').trim()
  if (execution !== 'generic') {
    throw new Error(
      `${action} needs the audio.cpp integration contract with generic task execution ` +
        `(received ${execution || 'no execution mode'}). Reload capabilities.`,
    )
  }
}

/**
 * Envelope keys that must never appear inside the inner ``request`` object when
 * the contract publishes no ``request_envelope_fields`` (offline floor).
 */
const TASKS_RUN_RESERVED_KEYS = Object.freeze([
  'model',
  'task',
  'input',
  'request',
  'busy_timeout_ms',
])

export function audioInferenceModelId(model, config = null) {
  const cfg = config || model?.config || {}
  return cfg.model_alias || model?.proxy_model_id || model?.proxy_name || model?.id || ''
}

/**
 * Normalize Studio/workspace bodies to audio.cpp ``request`` object fields.
 *
 * ``reservedKeys`` are the serving operation's envelope keys
 * (``request_envelope_fields`` from the v1 contract); they are dropped from the
 * inner object. Without that metadata the literal envelope list applies.
 */
export function tasksRunRequestObject(input = {}, reservedKeys = null) {
  let requestObj = input
  if (requestObj && typeof requestObj === 'object' && !Array.isArray(requestObj)) {
    if (requestObj.request && typeof requestObj.request === 'object') {
      requestObj = requestObj.request
    } else if (requestObj.input && typeof requestObj.input === 'object') {
      requestObj = requestObj.input
    }
  }
  if (!requestObj || typeof requestObj !== 'object' || Array.isArray(requestObj)) {
    return {}
  }
  const reserved =
    Array.isArray(reservedKeys) && reservedKeys.length ? reservedKeys : TASKS_RUN_RESERVED_KEYS
  const normalized = {}
  for (const [key, value] of Object.entries(requestObj)) {
    if (value == null || value === '') continue
    if (reserved.includes(key)) continue
    normalized[key] = value
  }
  return normalized
}

async function readErrorDetail(response) {
  const text = await response.text().catch(() => '')
  if (!text) return `HTTP ${response.status}`
  try {
    const json = JSON.parse(text)
    if (typeof json.detail === 'string') return json.detail
    if (json.error?.message) return json.error.message
    if (json.message) return json.message
    return text
  } catch {
    return text
  }
}

/**
 * Read an SSE body frame by frame and hand each ``data:`` payload to
 * ``onPayload``.
 *
 * SSE frames end at a blank line; a literal ``[DONE]`` ends the stream. Other
 * fields (``event:``, ``id:``, comments) are ignored so callers only see the
 * JSON the route emitted. A trailing frame without its blank line still
 * counts, so a clipped stream does not drop its last event.
 */
async function readSseDataPayloads(response, onPayload) {
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let ended = false

  const handleFrame = (frame) => {
    for (const line of frame.split('\n')) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data:')) continue
      const payload = trimmed.slice('data:'.length).trim()
      if (!payload) continue
      if (payload === '[DONE]') return true
      onPayload(payload)
    }
    return false
  }

  while (!ended) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    // SSE frames are separated by a blank line; the engine writes "data: <json>\n\n".
    let boundary = buffer.indexOf('\n\n')
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      if (handleFrame(frame)) {
        ended = true
        break
      }
      boundary = buffer.indexOf('\n\n')
    }
  }
  if (!ended && buffer.trim()) handleFrame(buffer)
}

/**
 * Stream a generic audio.cpp task through the contract's
 * ``POST /v1/tasks/stream`` operation.
 *
 * The envelope is the one ``runAudioTask`` builds for ``tasks_run`` — the
 * model id, the contract-filtered ``request`` object, and an optional
 * ``busy_timeout_ms`` — plus ``stream_format: "sse"``. Frames are reduced to
 * the audio.cpp task-stream vocabulary:
 *
 * - ``task.stream.event``: ``payload.event`` is the incremental event. It is
 *   forwarded to ``onEvent``, its ``partial_text`` (``{text}``) is appended to
 *   the running text (``onText`` receives the delta) and its
 *   ``partial_text_snapshot`` (``{text}``) replaces the running text. Base64
 *   ``audio`` is decoded and forwarded to ``onAudio``.
 * - ``task.stream.done``: ``payload.result`` is remembered, and its ``timing``
 *   goes to ``onTiming``.
 * - ``error``: the message is thrown.
 *
 * Unknown frame types are ignored so a newer engine can add events without
 * breaking this client. Resolves with every event, the accumulated text, the
 * done result (``null`` if the stream closed early) and the finished audio as
 * base64 (``result.audio``, else the last event audio).
 *
 * Event audio here is a task artifact, not a raw-PCM speech delta: callers
 * must not feed ``onAudio`` bytes to a PCM player without decoding them first.
 */
export async function streamAudioTask({
  modelId,
  // The stream transport is chosen by the contract operation, not by a task
  // name: task is accepted for symmetry with runAudioTask and stays unused.
  task: _task,
  input = {},
  busyTimeoutMs,
  signal,
  onEvent,
  onText,
  onAudio,
  onTiming,
} = {}) {
  requireGenericExecution('Task streaming')
  if (!audioStreamOperation()) {
    throw new Error(
      'Task streaming needs the audio.cpp integration contract ' +
        '(no POST /v1/tasks/stream operation). Reload capabilities.',
    )
  }
  const endpoint = audioTaskStreamRequestPath()
  const request = tasksRunRequestObject(input, audioStreamEnvelopeFields())
  const envelope = { model: modelId, request, stream_format: 'sse' }
  if (busyTimeoutMs != null) envelope.busy_timeout_ms = busyTimeoutMs

  const response = await sessionFetch(studioRequestUrl(endpoint), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      Authorization: 'Bearer local',
    },
    body: JSON.stringify(envelope),
    signal,
  })
  if (!response.ok) {
    throw new Error(await readErrorDetail(response))
  }

  const events = []
  let text = ''
  let result = null
  let eventAudioBase64 = ''

  const contentType = String(response.headers?.get?.('content-type') || '')
  if (contentType && !contentType.includes('text/event-stream')) {
    // The engine answers one JSON body when it did not stream; that body is
    // the done result, so the caller sees the same shape as an SSE run.
    const payload = await response.json()
    if (payload && typeof payload === 'object') {
      result = payload
      if (payload.timing) onTiming?.(payload.timing)
    }
  } else if (!response.body?.getReader) {
    throw new Error('The task stream response did not include an event stream.')
  } else {
    await readSseDataPayloads(response, (rawPayload) => {
      let frame
      try {
        frame = JSON.parse(rawPayload)
      } catch {
        return
      }
      const type = String(frame?.type || '')
      if (type === 'task.stream.event') {
        const event = frame.event
        if (!event || typeof event !== 'object') return
        events.push(event)
        onEvent?.(event)
        if (typeof event.partial_text_snapshot?.text === 'string') {
          text = event.partial_text_snapshot.text
        } else if (typeof event.partial_text?.text === 'string') {
          text += event.partial_text.text
          onText?.(event.partial_text.text)
        }
        if (typeof event.audio === 'string' && event.audio) {
          eventAudioBase64 = event.audio
          const bytes = base64ToUint8Array(event.audio)
          if (bytes.length) onAudio?.(bytes, event)
        }
      } else if (type === 'task.stream.done') {
        const doneResult = frame.result
        if (doneResult && typeof doneResult === 'object' && !Array.isArray(doneResult)) {
          result = doneResult
          if (doneResult.timing) onTiming?.(doneResult.timing)
        }
      } else if (type === 'error') {
        throw new Error(frame.message || frame.error?.message || 'Task stream failed')
      }
      // Any other frame type belongs to a newer engine: ignore it.
    })
  }

  const resultAudio = result && typeof result.audio === 'string' && result.audio ? result.audio : ''
  return {
    events,
    text,
    result,
    audioBase64: resultAudio || eventAudioBase64,
  }
}

/**
 * POST the contract's generic ``tasks/run`` operation — returns parsed JSON, or
 * ``{ blob, contentType }`` when the engine answers with an audio body.
 *
 * The operation's ``body_shape`` is always ``tasks-run`` under the v1 contract:
 * audio.cpp's ``{model, request}`` object, with the contract's envelope fields
 * filtered out of the inner request.
 */
export async function runAudioTask({ modelId, task, input = {}, busyTimeoutMs, signal } = {}) {
  requireGenericExecution('Audio task execution')
  const endpoint = audioTaskRequestPath(task)
  const request = tasksRunRequestObject(input, audioTaskEnvelopeFields(task))
  const envelope = { model: modelId, request }
  if (busyTimeoutMs != null) envelope.busy_timeout_ms = busyTimeoutMs

  const response = await sessionFetch(studioRequestUrl(endpoint), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: 'Bearer local',
    },
    body: JSON.stringify(envelope),
    signal,
  })
  if (!response.ok) {
    throw new Error(await readErrorDetail(response))
  }
  const contentType = response.headers.get('content-type') || ''
  if (contentType.includes('application/json')) {
    return response.json()
  }
  return { blob: await response.blob(), contentType }
}

/**
 * UI presentation only: which workspace tab a configured task opens. Route
 * selection never reads this table. Speech and transcription remain task
 * names, but generic execution renders them in the schema-driven task form, so
 * they map to the generic ``task`` surface.
 */
export function taskKindFromConfig(config = {}) {
  const task = String(config.task || '').toLowerCase()
  if (['asr', 'stt', 'transcription'].includes(task)) return 'transcribe'
  if (['vc', 'voice_conversion'].includes(task)) return 'convert'
  if (['svc', 's2s'].includes(task)) return 'convert'
  if (['sep', 'separation'].includes(task)) return 'separate'
  if (['vad', 'diar', 'diarization', 'align', 'alignment'].includes(task)) return 'analyze'
  if (['gen', 'music', 'sfx'].includes(task)) return 'music'
  if (['design', 'vdes', 'voice_design'].includes(task)) return 'design'
  // clon/clone are speech tasks (TTS / clone).
  if (['tts', 'speech', 'clon', 'clone'].includes(task) || !task) return 'speech'
  return 'task'
}

/** Map workspace tab id for deep links from a model config. */
export function audioTabFromConfig(config = {}) {
  const kind = taskKindFromConfig(config)
  // Generic execution has no dedicated Speech/Transcribe tabs.
  return ['speech', 'transcribe'].includes(kind) ? 'task' : kind
}

function base64ToUint8Array(b64) {
  const binary = atob(String(b64 || '').replace(/\s/g, ''))
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i)
  return bytes
}

/**
 * Decode audio.cpp ``/v1/tasks/run`` JSON into playable WAV blobs.
 * Primary track is ``audio`` (base64 WAV); separation also returns
 * ``named_audio_outputs[{id, audio}]``.
 */
export function extractAudioClipsFromTaskResult(result) {
  if (!result || typeof result !== 'object' || Array.isArray(result)) {
    return { clips: [], meta: null }
  }
  if (result.blob instanceof Blob) {
    return {
      clips: [{ id: 'audio', label: 'Audio', blob: result.blob, filename: 'audio.wav' }],
      meta: null,
    }
  }

  const clips = []
  if (typeof result.audio === 'string' && result.audio) {
    const bytes = base64ToUint8Array(result.audio)
    clips.push({
      id: 'audio',
      label: 'Audio',
      blob: new Blob([bytes], { type: 'audio/wav' }),
      filename: 'audio.wav',
      sample_rate: result.sample_rate,
      channels: result.channels,
    })
  }
  for (const [index, named] of (result.named_audio_outputs || []).entries()) {
    if (typeof named?.audio !== 'string' || !named.audio) continue
    const id = String(named.id || `stem-${index + 1}`)
    const bytes = base64ToUint8Array(named.audio)
    clips.push({
      id,
      label: id,
      blob: new Blob([bytes], { type: 'audio/wav' }),
      filename: `${id.replace(/[^a-zA-Z0-9._-]+/g, '_') || 'stem'}.wav`,
      sample_rate: named.sample_rate,
      channels: named.channels,
    })
  }

  const meta = { ...result }
  delete meta.audio
  delete meta.named_audio_outputs
  return { clips, meta: Object.keys(meta).length ? meta : null }
}
