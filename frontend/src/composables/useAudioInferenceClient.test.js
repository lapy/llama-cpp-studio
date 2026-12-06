import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import * as audioClient from './useAudioInferenceClient'
import {
  audioInferenceModelId,
  audioTabFromConfig,
  extractAudioClipsFromTaskResult,
  runAudioTask,
  streamAudioTask,
  taskKindFromConfig,
  tasksRunRequestObject,
} from './useAudioInferenceClient'
import {
  audioContract,
  audioTaskBodyShape,
  audioTaskDefaultsKey,
  audioTaskEndpoint,
  audioTaskRequestPath,
  OFFLINE_AUDIO_CONTRACT,
  resetAudioContract,
} from './useAudioContract'
import { AUDIO_CONTRACT_OPERATIONS, audioContractFixture } from '@/test-fixtures/audioContract'

function base64Of(bytes) {
  let binary = ''
  for (const byte of bytes) binary += String.fromCharCode(byte)
  return btoa(binary)
}

function sseResponse(frames) {
  const encoder = new TextEncoder()
  const body = new ReadableStream({
    start(controller) {
      for (const frame of frames) controller.enqueue(encoder.encode(frame))
      controller.close()
    },
  })
  return {
    ok: true,
    headers: { get: () => 'text/event-stream; charset=utf-8' },
    body,
  }
}

/** A contract without the stream transport row. */
function contractWithoutStream() {
  return audioContractFixture({
    operations: AUDIO_CONTRACT_OPERATIONS.filter((operation) => operation.id !== 'tasks_stream'),
  })
}

describe('useAudioInferenceClient', () => {
  beforeEach(() => {
    resetAudioContract()
    audioContract.value = audioContractFixture()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    resetAudioContract()
  })

  it('does not expose the removed native WebUI helper', () => {
    expect(audioClient.audioCppUpstreamUiUrl).toBeUndefined()
  })

  it('resolves inference model id from alias then proxy ids', () => {
    expect(
      audioInferenceModelId(
        { id: 'pkg/demo', proxy_model_id: 'swap-id' },
        { model_alias: 'friendly' },
      ),
    ).toBe('friendly')
    expect(audioInferenceModelId({ id: 'pkg/demo', proxy_name: 'proxy' })).toBe('proxy')
    expect(audioInferenceModelId({ id: 'pkg/demo' })).toBe('pkg/demo')
  })

  it('maps config task to workspace tab kind; speech and ASR stay on the task tab', () => {
    expect(taskKindFromConfig({ task: 'asr' })).toBe('transcribe')
    expect(taskKindFromConfig({ task: 'tts' })).toBe('speech')
    expect(taskKindFromConfig({ task: 'clon' })).toBe('speech')
    expect(taskKindFromConfig({ task: 'gen' })).toBe('music')
    expect(taskKindFromConfig({ task: 'vc' })).toBe('convert')
    // Generic execution has no dedicated Speech/Transcribe tabs.
    expect(audioTabFromConfig({ task: 'asr' })).toBe('task')
    expect(audioTabFromConfig({ task: 'tts' })).toBe('task')
    expect(audioTabFromConfig({ task: 'gen' })).toBe('music')
    expect(audioTabFromConfig({ task: 'vc' })).toBe('convert')
  })

  it('falls through to the generic route on the offline floor', () => {
    resetAudioContract()
    // Offline floor: no operations table → every task hits the generic route.
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
    expect(audioTaskRequestPath('tts')).toBe('/v1/tasks/run')
    expect(audioTaskDefaultsKey('tts')).toBe('task_defaults')
    expect(audioTaskBodyShape('tts')).toBe('tasks-run')
  })

  it('posts generic tasks to the same-origin management /v1/tasks/run route', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: true }),
    })
    vi.stubGlobal('fetch', fetchMock)
    const signal = new AbortController().signal

    const result = await runAudioTask({
      modelId: 'vad-demo',
      task: 'vad',
      input: { audio: '/a.wav' },
      signal,
    })

    expect(result).toEqual({ ok: true })
    // The contract's /audioapi/... path belongs to the proxy dataplane; the
    // browser management origin serves the same route as /v1/tasks/run.
    expect(fetchMock).toHaveBeenCalledWith(
      'http://studio.test/v1/tasks/run',
      expect.objectContaining({ method: 'POST', signal }),
    )
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      model: 'vad-demo',
      request: { audio: '/a.wav' },
    })
  })

  it('omits the envelope keys the operation contract publishes', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: async () => ({ segments: [] }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await runAudioTask({
      modelId: 'vad-demo',
      task: 'vad',
      input: { model: 'stale-model', busy_timeout_ms: 2500, audio: '/a.wav' },
      busyTimeoutMs: 1000,
    })

    expect(fetchMock.mock.calls[0][0]).toBe('http://studio.test/v1/tasks/run')
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      model: 'vad-demo',
      busy_timeout_ms: 1000,
      request: { audio: '/a.wav' },
    })
  })

  it('returns an audio body when the engine answers with a blob', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        headers: { get: () => 'audio/wav' },
        blob: async () => new Blob([new Uint8Array([1, 2, 3])], { type: 'audio/wav' }),
      }),
    )

    const result = await runAudioTask({ modelId: 'tts-demo', task: 'tts', input: { text: 'hi' } })
    expect(result.contentType).toBe('audio/wav')
    expect(result.blob.size).toBe(3)
  })

  it('surfaces the HTTP detail for a rejected task', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        text: async () => JSON.stringify({ detail: 'request.text is required' }),
      }),
    )

    await expect(runAudioTask({ modelId: 'tts-demo', task: 'tts', input: {} })).rejects.toThrow(
      'request.text is required',
    )
  })

  it('refuses to run a task when the contract does not declare generic execution', async () => {
    const payload = audioContractFixture()
    delete payload.execution
    audioContract.value = payload
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)

    await expect(
      runAudioTask({ modelId: 'tts-demo', task: 'tts', input: { text: 'hi' } }),
    ).rejects.toThrow(/generic task execution/)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('streams a generic task through POST /v1/tasks/stream', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    const wavBytes = new Uint8Array([0x52, 0x49, 0x46, 0x46])
    const audio = base64Of(wavBytes)
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        sseResponse([
          'data: {"type":"task.stream.event","event":{"partial_text":{"text":"Hel"}}}\n\n',
          'data: {"type":"task.stream.event","event":{"partial_text_snapshot":{"text":"Hello "}}}\n\n',
          'data: {"type":"task.stream.event","event":{"partial_text":{"text":"world"}}}\n\n',
          `data: {"type":"task.stream.event","event":{"audio":"${audio}"}}\n\n`,
          `data: {"type":"task.stream.done","result":{"audio":"${audio}","timing":{"ttft_ms":9}}}\n\n`,
          'data: [DONE]\n\n',
        ]),
      )
    vi.stubGlobal('fetch', fetchMock)
    const signal = new AbortController().signal
    const events = []
    const deltas = []
    const audioFrames = []
    let timing = null

    const streamed = await streamAudioTask({
      modelId: 'tts-demo',
      task: 'tts',
      input: { model: 'stale-model', busy_timeout_ms: 1, text: 'Hello world' },
      busyTimeoutMs: 1500,
      signal,
      onEvent: (event) => events.push(event),
      onText: (delta) => deltas.push(delta),
      onAudio: (bytes) => audioFrames.push(Array.from(bytes)),
      onTiming: (value) => {
        timing = value
      },
    })

    expect(fetchMock.mock.calls[0][0]).toBe('http://studio.test/v1/tasks/stream')
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ method: 'POST', signal })
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      model: 'tts-demo',
      busy_timeout_ms: 1500,
      request: { text: 'Hello world' },
      stream_format: 'sse',
    })
    expect(fetchMock.mock.calls[0][1].headers.get('Accept')).toBe('text/event-stream')
    expect(events).toHaveLength(4)
    // partial_text appends; partial_text_snapshot replaces the running text.
    expect(deltas).toEqual(['Hel', 'world'])
    expect(streamed.text).toBe('Hello world')
    expect(audioFrames).toEqual([Array.from(wavBytes)])
    expect(timing).toEqual({ ttft_ms: 9 })
    expect(streamed.result).toEqual({ audio, timing: { ttft_ms: 9 } })
    expect(streamed.audioBase64).toBe(audio)
  })

  it('returns the last event audio when the done result carries none', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    const firstAudio = base64Of(new Uint8Array([1, 2]))
    const lastAudio = base64Of(new Uint8Array([3, 4]))
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          sseResponse([
            `data: {"type":"task.stream.event","event":{"audio":"${firstAudio}"}}\n\n`,
            `data: {"type":"task.stream.event","event":{"audio":"${lastAudio}"}}\n\n`,
            'data: {"type":"task.stream.done","result":{"timing":{"wall_ms":12}}}\n\n',
            'data: [DONE]\n\n',
          ]),
        ),
    )

    const streamed = await streamAudioTask({
      modelId: 'music-demo',
      task: 'gen',
      input: { text: 'lofi' },
    })

    expect(streamed.events).toHaveLength(2)
    expect(streamed.result).toEqual({ timing: { wall_ms: 12 } })
    expect(streamed.audioBase64).toBe(lastAudio)
  })

  it('ignores unknown or malformed task stream frames', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          sseResponse([
            'data: {"type":"task.stream.heartbeat","sequence":3}\n\n',
            'data: not-json\n\n',
            'data: {"type":"task.stream.event"}\n\n',
            'data: {"type":"task.stream.event","event":{"future_field":true}}\n\n',
            'data: {"type":"task.stream.done"}\n\n',
            'data: [DONE]\n\n',
          ]),
        ),
    )

    const streamed = await streamAudioTask({
      modelId: 'vad-demo',
      task: 'vad',
      input: { audio: '/a.wav' },
    })

    expect(streamed.events).toEqual([{ future_field: true }])
    expect(streamed.text).toBe('')
    expect(streamed.result).toBeNull()
    expect(streamed.audioBase64).toBe('')
  })

  it('fails the task stream on an SSE error frame', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          sseResponse([
            'data: {"type":"error","message":"model is not loaded"}\n\n',
            'data: [DONE]\n\n',
          ]),
        ),
    )

    await expect(
      streamAudioTask({ modelId: 'tts-demo', task: 'tts', input: { text: 'hi' } }),
    ).rejects.toThrow('model is not loaded')
  })

  it('surfaces the HTTP detail for a rejected task stream', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        text: async () => JSON.stringify({ detail: 'request.text is required' }),
      }),
    )

    await expect(streamAudioTask({ modelId: 'tts-demo', task: 'tts', input: {} })).rejects.toThrow(
      'request.text is required',
    )
  })

  it('accepts a single JSON task body when the engine does not stream', async () => {
    vi.stubGlobal('window', { location: { origin: 'http://studio.test' } })
    const audio = base64Of(new Uint8Array([82, 73, 70, 70]))
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      headers: { get: () => 'application/json' },
      json: async () => ({ audio, timing: { wall_ms: 5 } }),
    })
    vi.stubGlobal('fetch', fetchMock)
    let timing = null

    const streamed = await streamAudioTask({
      modelId: 'tts-demo',
      task: 'tts',
      input: { text: 'hi' },
      onTiming: (value) => {
        timing = value
      },
    })

    expect(fetchMock.mock.calls[0][0]).toBe('http://studio.test/v1/tasks/stream')
    expect(streamed.events).toEqual([])
    expect(streamed.result).toEqual({ audio, timing: { wall_ms: 5 } })
    expect(streamed.audioBase64).toBe(audio)
    expect(timing).toEqual({ wall_ms: 5 })
  })

  it('refuses to stream a task when the contract has no stream operation', async () => {
    audioContract.value = contractWithoutStream()
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)

    await expect(
      streamAudioTask({ modelId: 'tts-demo', task: 'tts', input: { text: 'hi' } }),
    ).rejects.toThrow(/\/v1\/tasks\/stream/)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('refuses to stream when the contract does not declare generic execution', async () => {
    const payload = audioContractFixture()
    delete payload.execution
    audioContract.value = payload
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)

    await expect(
      streamAudioTask({ modelId: 'tts-demo', task: 'tts', input: { text: 'hi' } }),
    ).rejects.toThrow(/generic task execution/)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('preserves engine input names without inventing conversion aliases', () => {
    expect(
      tasksRunRequestObject({
        source_audio: '/data/src.wav',
        target_voice: '/data/ref.wav',
      }),
    ).toEqual({
      source_audio: '/data/src.wav',
      target_voice: '/data/ref.wav',
    })
  })

  it('filters the inner request with the contract envelope fields', () => {
    const envelopeFields = ['busy_timeout_ms', 'model', 'request']

    // Flat input: only the contract's envelope keys are stripped.
    expect(
      tasksRunRequestObject(
        { model: 'stale-model', busy_timeout_ms: 2500, text: 'hello', voice: 'alba' },
        envelopeFields,
      ),
    ).toEqual({ text: 'hello', voice: 'alba' })

    // A nested request object is still unwrapped first, then filtered.
    expect(
      tasksRunRequestObject(
        {
          model: 'stale-model',
          busy_timeout_ms: 2500,
          request: { model: 'inner-model', text: 'hello', temperature: 0.5 },
        },
        envelopeFields,
      ),
    ).toEqual({ text: 'hello', temperature: 0.5 })

    // The supplied list is authoritative, not merged with the fallback.
    expect(
      tasksRunRequestObject(
        { model: 'stale-model', task: 'kept', busy_timeout_ms: 2500, text: 'hello' },
        ['model'],
      ),
    ).toEqual({ task: 'kept', busy_timeout_ms: 2500, text: 'hello' })
  })

  it('keeps the literal reserved keys when the contract publishes no envelope fields', () => {
    const input = {
      model: 'stale-model',
      task: 'tts',
      busy_timeout_ms: 2500,
      text: 'hello',
      voice: 'alba',
    }

    // Omitted, null, and empty metadata all keep the historical fallback list.
    for (const reservedKeys of [undefined, null, []]) {
      expect(tasksRunRequestObject(input, reservedKeys)).toEqual({
        text: 'hello',
        voice: 'alba',
      })
    }
  })

  it('decodes base64 WAV task results into playable blobs', async () => {
    // Minimal RIFF/WAV header bytes → base64 "UklGRgAAAABXQVZF..."
    const wavBytes = new Uint8Array([
      0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45, 0x66, 0x6d, 0x74,
      0x20,
    ])
    let binary = ''
    for (const byte of wavBytes) binary += String.fromCharCode(byte)
    const b64 = btoa(binary)

    const { clips, meta } = extractAudioClipsFromTaskResult({
      audio: b64,
      sample_rate: 48000,
      channels: 2,
      timing: { wall_ms: 12, rtf: 0.5 },
      named_audio_outputs: [{ id: 'drums', audio: b64, sample_rate: 48000, channels: 2 }],
    })

    expect(clips).toHaveLength(2)
    expect(clips[0].filename).toBe('audio.wav')
    expect(clips[0].blob.type).toBe('audio/wav')
    expect(clips[1].id).toBe('drums')
    expect(clips[1].filename).toBe('drums.wav')
    expect(meta).toEqual({
      sample_rate: 48000,
      channels: 2,
      timing: { wall_ms: 12, rtf: 0.5 },
    })
    expect(await clips[0].blob.arrayBuffer()).toBeTruthy()
  })

  it('returns no clips for analysis-only task JSON', () => {
    const { clips, meta } = extractAudioClipsFromTaskResult({
      segments: [{ start_sample: 0, end_sample: 10, confidence: 0.9 }],
      timing: { wall_ms: 3 },
    })
    expect(clips).toEqual([])
    expect(meta).toEqual({
      segments: [{ start_sample: 0, end_sample: 10, confidence: 0.9 }],
      timing: { wall_ms: 3 },
    })
  })

  it('accepts a direct blob payload from audio task callers', () => {
    const blob = new Blob([new Uint8Array([1, 2])], { type: 'audio/wav' })
    const { clips, meta } = extractAudioClipsFromTaskResult({ blob })
    expect(meta).toBeNull()
    expect(clips).toHaveLength(1)
    expect(clips[0].blob).toBe(blob)
    expect(clips[0].filename).toBe('audio.wav')
  })

  it('ignores empty or non-object task payloads', () => {
    expect(extractAudioClipsFromTaskResult(null)).toEqual({ clips: [], meta: null })
    expect(extractAudioClipsFromTaskResult('nope')).toEqual({ clips: [], meta: null })
    expect(extractAudioClipsFromTaskResult([])).toEqual({ clips: [], meta: null })
  })
})
