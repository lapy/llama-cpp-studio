import { ref } from 'vue'
import { sessionFetch } from '@/api/sessionFetch.js'
import { audioExtensionPath } from '@/engines/registry.js'

/**
 * Single client-side view of the composed audio.cpp integration contract
 * (GET /api/engines/audio_cpp/audio/contract, resolved from the engine
 * registry). Task→operation routing, public endpoint and defaults-key tables
 * come from here — never re-derived from task/family strings in the frontend.
 *
 * Only the v1 schema is accepted: audio.cpp execution is generic (the
 * upstream OpenAPI task surface). There is no registry-table fallback, so an
 * unknown schema is a mismatch and an unusable offline floor.
 */

export const AUDIO_CONTRACT_SCHEMA = 'audio-cpp.studio-contract/v1'

/** Management-origin path of the composed contract, from the audio descriptor. */
export function audioContractPath() {
  return audioExtensionPath('contract')
}

/**
 * The only offline facts kept on the client: Studio's generic task route and
 * the Studio-owned defaults bucket. With no operations table loaded, every
 * task falls through to the generic route. All real routing arrives from the
 * live payload, and generic execution is the only execution mode the client
 * implements.
 */
export const OFFLINE_AUDIO_CONTRACT = {
  schema: AUDIO_CONTRACT_SCHEMA,
  execution: 'generic',
  generic_studio_path: '/audioapi/v1/tasks/run',
  generic_native_path: '/v1/tasks/run',
  defaults_keys: { tasks_run: 'task_defaults' },
  task_routing: {},
  operations: [],
  family_routing: {},
  drift_warnings: [],
  engine_version: '',
}

/** Fresh mutable copy of the offline floor (refs must never share tables). */
function offlineContract() {
  return {
    ...OFFLINE_AUDIO_CONTRACT,
    defaults_keys: { ...OFFLINE_AUDIO_CONTRACT.defaults_keys },
    task_routing: {},
    operations: [],
    family_routing: {},
    drift_warnings: [],
  }
}

export const audioContract = ref(offlineContract())
export const audioContractLoaded = ref(false)
export const audioContractError = ref('')
/** HTTP status of the last contract load (0 = transport/network failure). */
export const audioContractStatus = ref(0)
/** True when a 200 response carried a schema this client does not implement. */
export const audioContractSchemaMismatch = ref(false)
/** Schema string the server actually sent, for the mismatch message. */
export const audioContractSchema = ref('')

let inflight = null
let requestSequence = 0

/** Test/support hook: drop every module-level singleton back to the floor. */
export function resetAudioContract() {
  requestSequence += 1
  inflight = null
  audioContract.value = offlineContract()
  audioContractLoaded.value = false
  audioContractError.value = ''
  audioContractStatus.value = 0
  audioContractSchemaMismatch.value = false
  audioContractSchema.value = ''
}

/**
 * Fetch (or reuse) the composed contract for the active engine version.
 *
 * A forced refetch intentionally resets the composed tables before the network
 * round-trip: after an engine/model change a previous version's task_routing
 * must never answer, even if the new request fails. A failed load also leaves
 * the offline floor (never the previous payload) behind.
 */
export async function fetchAudioContract({ force = false } = {}) {
  if (inflight && !force) return inflight

  if (force) {
    audioContract.value = offlineContract()
    audioContractLoaded.value = false
    audioContractError.value = ''
    audioContractStatus.value = 0
    audioContractSchemaMismatch.value = false
    audioContractSchema.value = ''
  }

  const sequence = ++requestSequence
  const request = (async () => {
    try {
      const response = await sessionFetch(audioContractPath(), {
        headers: { Authorization: 'Bearer local' },
      })
      if (!response.ok) {
        const payload = await response.json().catch(() => null)
        const error = new Error(payload?.detail || `HTTP ${response.status}`)
        error.status = response.status
        throw error
      }
      const data = await response.json()
      const schema = typeof data?.schema === 'string' ? data.schema : ''
      if (schema !== AUDIO_CONTRACT_SCHEMA) {
        if (sequence === requestSequence) {
          audioContract.value = offlineContract()
          audioContractLoaded.value = false
          audioContractStatus.value = response.status || 200
          audioContractSchemaMismatch.value = true
          audioContractSchema.value = schema
          audioContractError.value =
            'Audio contract schema mismatch: expected ' +
            `${AUDIO_CONTRACT_SCHEMA}, received ${schema || '(none)'}.`
        }
        return audioContract.value
      }
      const execution = typeof data?.execution === 'string' ? data.execution.trim() : ''
      if (execution !== 'generic') {
        if (sequence === requestSequence) {
          audioContract.value = offlineContract()
          audioContractLoaded.value = false
          audioContractStatus.value = response.status || 200
          audioContractSchemaMismatch.value = false
          audioContractSchema.value = schema
          audioContractError.value =
            'Audio contract does not declare generic execution: ' +
            `received ${execution || '(none)'}. Reload capabilities.`
        }
        return audioContract.value
      }
      if (sequence !== requestSequence) return audioContract.value
      audioContract.value = { ...offlineContract(), ...data, schema, execution }
      audioContractLoaded.value = true
      audioContractError.value = ''
      audioContractStatus.value = response.status || 200
      audioContractSchemaMismatch.value = false
      audioContractSchema.value = schema
      return audioContract.value
    } catch (error) {
      // 409 = no active modern engine yet; network/5xx = capability discovery
      // failed. Both keep the offline floor so forms can still render
      // defaults, but the status is preserved so callers can say which.
      if (sequence === requestSequence) {
        audioContract.value = offlineContract()
        audioContractLoaded.value = false
        audioContractError.value = error?.message || String(error)
        audioContractStatus.value = Number(error?.status) || 0
        audioContractSchemaMismatch.value = false
        audioContractSchema.value = ''
      }
      return audioContract.value
    } finally {
      if (inflight === request) inflight = null
    }
  })()
  inflight = request
  return request
}

function operationsBy() {
  const byId = new Map()
  for (const op of audioContract.value.operations || []) byId.set(op.id, op)
  return byId
}

/** Sanitized ``request_envelope_fields`` of one operation row ([] when absent). */
function envelopeFieldsFor(operation) {
  const fields = operation?.request_envelope_fields
  if (!Array.isArray(fields)) return []
  return fields.filter((field) => typeof field === 'string' && field.length > 0)
}

/**
 * The generic operation serving every task.
 *
 * Generic execution is the only mode: every task runs through the upstream
 * ``tasks_run`` operation, so the per-task registry tables are never consulted.
 * ``null`` when the contract publishes no ``tasks_run`` row (the offline
 * floor), which callers treat as no routing rather than guessing a specialized
 * operation.
 */
export function audioOperationForTask(_task) {
  return operationsBy().get('tasks_run') || null
}

/** Public (Studio proxy) endpoint a task's requests go to. */
export function audioTaskEndpoint(task) {
  const op = audioOperationForTask(task)
  return op?.studio_path || audioContract.value.generic_studio_path
}

/**
 * Same-origin management path for a contract ``studio_path``.
 *
 * Contract paths describe the Studio proxy dataplane, where ``/audioapi`` is
 * stripped before forwarding (backend/proxy/studio/dataplane.py). The browser
 * talks to the management origin instead: backend/main.py mounts the generic
 * task route as ``/tasks/run`` under ``/v1`` and the audio routes under
 * ``/v1/audio``. Only the dataplane-only ``/audioapi`` prefix is rewritten;
 * every other contract path is already a management path.
 */
export function managementAudioPath(endpoint) {
  const value = String(endpoint || '').trim()
  if (value.startsWith('/audioapi/')) return value.slice('/audioapi'.length)
  return value
}

/** Browser-safe management path a task's requests go to. */
export function audioTaskRequestPath(task) {
  return managementAudioPath(audioTaskEndpoint(task))
}

/** Studio-persistence defaults bucket for a task's serving operation. */
export function audioTaskDefaultsKey(task) {
  const op = audioOperationForTask(task)
  if (op?.request_defaults_key) return op.request_defaults_key
  const contract = audioContract.value
  return (contract.defaults_keys || {}).tasks_run || 'task_defaults'
}

/** True when a task runs through the generic ``tasks/run`` envelope. */
export function audioTaskIsGeneric(task) {
  return audioOperationForTask(task)?.id === 'tasks_run'
}

/** Request-body envelope: tasks-run (the only generic task shape). */
export function audioTaskBodyShape(task) {
  return audioOperationForTask(task)?.body_shape || 'tasks-run'
}

/**
 * Envelope keys the serving operation accepts next to its ``request`` object.
 *
 * v1 contracts publish the upstream request model's top-level fields as
 * ``request_envelope_fields`` (generic ``tasks_run`` → ``busy_timeout_ms``,
 * ``model``, ``request``). The offline floor carries no such metadata, so
 * callers fall back to their own reserved-key list.
 */
export function audioTaskEnvelopeFields(task) {
  return envelopeFieldsFor(audioOperationForTask(task))
}

/** Declared SSE event schemas for a task's serving operation ([] when absent). */
export function audioTaskSseEvents(task) {
  const events = audioOperationForTask(task)?.sse_events
  return Array.isArray(events) ? [...events] : []
}

/**
 * The contract's generic streaming transport (``POST /v1/tasks/stream``).
 *
 * It is a transport variant of ``tasks_run``, never a task route: it serves no
 * tasks. The native path is authoritative because v1 derives ids generically;
 * the operation id is the fallback for a payload whose path moved. ``null``
 * means the engine publishes no stream transport, so callers must not guess
 * one.
 */
export function audioStreamOperation() {
  const operations = audioContract.value.operations || []
  const byPath = operations.find(
    (operation) =>
      String(operation?.native_path || '').trim() === '/v1/tasks/stream' &&
      String(operation?.method || '')
        .trim()
        .toUpperCase() === 'POST',
  )
  if (byPath) return byPath
  return operations.find((operation) => operation?.id === 'tasks_stream') || null
}

/** Browser-safe management path for the generic task stream. */
export function audioTaskStreamRequestPath() {
  return managementAudioPath(audioStreamOperation()?.studio_path || '/v1/tasks/stream')
}

/** Envelope keys the generic stream operation accepts next to its ``request``. */
export function audioStreamEnvelopeFields() {
  return envelopeFieldsFor(audioStreamOperation())
}

/** True when a contract endpoint string is the generic tasks/run surface. */
export function audioEndpointIsGeneric(endpoint) {
  const value = String(endpoint || '').trim()
  if (!value) return false
  const contract = audioContract.value
  return (
    value === (contract.generic_studio_path || OFFLINE_AUDIO_CONTRACT.generic_studio_path) ||
    value === (contract.generic_native_path || OFFLINE_AUDIO_CONTRACT.generic_native_path)
  )
}

/**
 * Apply generic execution to a model request policy.
 *
 * Generic execution is the only mode: a per-model scan payload can never pin a
 * dedicated operation, endpoint or body shape, so those fields are always
 * replaced with the generic task route.
 */
export function audioExecutionPolicy(policy) {
  const contract = audioContract.value
  return {
    ...(policy || {}),
    operation_id: 'tasks_run',
    api_endpoint: contract.generic_studio_path || OFFLINE_AUDIO_CONTRACT.generic_studio_path,
    body_shape: 'tasks-run',
  }
}
