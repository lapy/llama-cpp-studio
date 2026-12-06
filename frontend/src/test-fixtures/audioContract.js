/**
 * Real-shape fixtures for the two payloads the audio workspace composes from:
 * the composed audio contract endpoint and the parameter registry.
 *
 * The contract fixture is the v1 payload of an OpenAPI-capable audio.cpp whose
 * execution is generic: the operation table is derived from the upstream
 * document and every task runs through ``tasks_run``. The operation rows mirror
 * the backend composer field-for-field, so a route/envelope mistake in the
 * frontend cannot be hidden by a mock-shaped object.
 */

import { AUDIO_CONTRACT_SCHEMA } from '@/composables/useAudioContract'

export { AUDIO_CONTRACT_SCHEMA }
export const AUDIO_CONTRACT_FINGERPRINT = 'f'.repeat(64)

function operation({
  id,
  nativePath,
  studioPath,
  method,
  encodings,
  responses,
  errors,
  requestDefaultsKey,
  bodyShape,
  requestEnvelopeFields,
  sseEvents,
  requestSchema = null,
  requestFields = [],
  responseSchema = null,
}) {
  return {
    id,
    native_path: nativePath,
    studio_path: studioPath,
    method,
    encodings: [...encodings],
    responses: [...responses],
    errors,
    serves_tasks: [],
    provenance: 'upstream',
    served: true,
    upstream_only: false,
    request_defaults_key: requestDefaultsKey,
    body_shape: bodyShape,
    request_schema: requestSchema,
    request_fields: [...requestFields],
    request_envelope_fields: [...requestEnvelopeFields],
    sse_events: [...sseEvents],
    response_schema: responseSchema,
  }
}

/** v1 operation table of an OpenAPI-capable audio.cpp (generic execution). */
export const AUDIO_CONTRACT_OPERATIONS = Object.freeze([
  operation({
    id: 'tasks_run',
    nativePath: '/v1/tasks/run',
    studioPath: '/audioapi/v1/tasks/run',
    method: 'POST',
    encodings: ['json'],
    responses: ['json', 'audio', 'sse-events'],
    errors: 'openai-envelope',
    requestDefaultsKey: 'task_defaults',
    bodyShape: 'tasks-run',
    requestSchema: { $ref: '#/components/schemas/NestedRunRequest' },
    requestFields: ['busy_timeout_ms', 'model', 'request'],
    requestEnvelopeFields: ['busy_timeout_ms', 'model', 'request'],
    sseEvents: ['TaskProgressEvent', 'TaskDoneEvent'],
    responseSchema: { $ref: '#/components/schemas/TaskRunResult' },
  }),
  operation({
    id: 'tasks_stream',
    nativePath: '/v1/tasks/stream',
    studioPath: '/v1/tasks/stream',
    method: 'POST',
    encodings: ['json'],
    responses: ['sse-events', 'json'],
    errors: 'openai-envelope',
    requestDefaultsKey: 'task_defaults',
    bodyShape: 'tasks-run',
    requestSchema: { $ref: '#/components/schemas/NestedRunRequest' },
    requestFields: ['busy_timeout_ms', 'include_artifacts', 'model', 'request', 'stream_format'],
    requestEnvelopeFields: ['busy_timeout_ms', 'model', 'request', 'stream_format'],
    sseEvents: ['TaskStreamEvent', 'TaskStreamDone', 'StreamError'],
    responseSchema: null,
  }),
])

/**
 * Family observations the composer annotates onto a v1 payload. Tasks still
 * drive the workspace presentation; the execution flag owns transport.
 */
export function audioFamilyRoutingFixture() {
  return {
    omnivoice: {
      tasks: ['tts', 'vdes', 'clon'],
      modes: ['offline', 'streaming'],
      endpoints: [],
      api_endpoint: null,
      instructions_policy: 'soft_tags',
    },
    qwen3_asr: {
      tasks: ['asr', 'stt'],
      modes: ['offline'],
      endpoints: [],
      api_endpoint: null,
      instructions_policy: 'none',
    },
    pocket_tts: {
      tasks: ['tts'],
      modes: ['offline', 'streaming'],
      endpoints: [],
      api_endpoint: null,
      instructions_policy: 'none',
    },
    ace_step: {
      tasks: ['gen'],
      modes: ['offline'],
      endpoints: [],
      api_endpoint: null,
      instructions_policy: 'none',
    },
    heartmula: {
      tasks: ['gen'],
      modes: ['offline'],
      endpoints: [],
      api_endpoint: null,
      instructions_policy: 'none',
    },
    htdemucs: {
      tasks: ['sep'],
      modes: ['offline'],
      endpoints: [],
      api_endpoint: null,
      instructions_policy: 'none',
    },
  }
}

/** Every task the engine declares runs through the one generic operation. */
export function audioGenericTaskRouting(familyRouting) {
  const routing = {}
  for (const entry of Object.values(familyRouting || {})) {
    for (const task of entry.tasks || []) {
      const key = String(task).trim().toLowerCase()
      if (key) routing[key] = 'tasks_run'
    }
  }
  return routing
}

/**
 * Composed v1 contract as returned by the contract route.
 *
 * `validated_through` / `engine_supported` are optional upstream-side fields
 * from the compatibility workstream; they are only included when a test asks
 * for them, exactly like the backend omits them until deployed.
 */
export function audioContractFixture({
  operations = AUDIO_CONTRACT_OPERATIONS,
  familyRouting,
  taskRouting,
  ...overrides
} = {}) {
  const clonedOperations = operations.map((op) => ({
    ...op,
    encodings: [...(op.encodings || [])],
    responses: [...(op.responses || [])],
    serves_tasks: [...(op.serves_tasks || [])],
    request_fields: [...(op.request_fields || [])],
    request_envelope_fields: [...(op.request_envelope_fields || [])],
    sse_events: [...(op.sse_events || [])],
  }))
  const families = familyRouting || audioFamilyRoutingFixture()
  return {
    schema: AUDIO_CONTRACT_SCHEMA,
    operation_source: 'upstream',
    execution: 'generic',
    operations: clonedOperations,
    provenance: Object.fromEntries(
      clonedOperations.map((op) => [op.id, op.provenance || 'upstream']),
    ),
    defaults_keys: { tasks_run: 'task_defaults' },
    task_routing: taskRouting || audioGenericTaskRouting(families),
    generic_studio_path: '/audioapi/v1/tasks/run',
    families: Object.keys(families),
    family_routing: families,
    drift_warnings: [],
    upstream_contract: true,
    descriptor_fingerprint: AUDIO_CONTRACT_FINGERPRINT,
    engine_version: 'v0.9.7',
    contract_fingerprint: AUDIO_CONTRACT_FINGERPRINT,
    contract_changed: false,
    scanned_at: '2026-11-20T12:00:00Z',
    ...overrides,
  }
}

/** Minimal real-shape GET /api/models/param-registry payload. */
export function audioParamRegistryFixture(overrides = {}) {
  return {
    sections: [],
    runtime_profiles: {},
    scan_error: null,
    scan_pending: false,
    profile_fingerprint: null,
    inspection: null,
    compatibility_warnings: [],
    task_profile: null,
    request_field_groups: [],
    request_defaults_key: '',
    api_endpoint: '',
    request_policy: null,
    api_example_hint: '',
    instructions_policy: '',
    instructions_policy_source: '',
    instructions_vocabulary: null,
    supports_voice_presets: false,
    policy_family: '',
    policy_task: '',
    contract_fingerprint: '',
    contract_changed: false,
    contract_review_required: false,
    discovery_source: '',
    catalog_source: '',
    contract_drift_warnings: [],
    last_reviewed_fingerprint: '',
    sidecar_session_fields: [],
    family_dependencies: {},
    packaged_voices: [],
    workspace_request_fields: [],
    ...overrides,
  }
}
