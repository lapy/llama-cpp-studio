import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  AUDIO_CONTRACT_SCHEMA,
  audioContract,
  audioContractError,
  audioContractLoaded,
  audioContractPath,
  audioContractSchemaMismatch,
  audioContractSchema,
  audioContractStatus,
  audioEndpointIsGeneric,
  audioExecutionPolicy,
  audioOperationForTask,
  audioStreamEnvelopeFields,
  audioStreamOperation,
  audioTaskBodyShape,
  audioTaskDefaultsKey,
  audioTaskEndpoint,
  audioTaskEnvelopeFields,
  audioTaskIsGeneric,
  audioTaskRequestPath,
  audioTaskSseEvents,
  audioTaskStreamRequestPath,
  fetchAudioContract,
  managementAudioPath,
  OFFLINE_AUDIO_CONTRACT,
  resetAudioContract,
} from './useAudioContract'
import { AUDIO_CONTRACT_OPERATIONS, audioContractFixture } from '@/test-fixtures/audioContract'

const TASKS_RUN_ENVELOPE_FIELDS = ['busy_timeout_ms', 'model', 'request']
const TASKS_STREAM_ENVELOPE_FIELDS = ['busy_timeout_ms', 'model', 'request', 'stream_format']

function mockJsonResponse(payload, { ok = true, status = 200 } = {}) {
  return vi.fn().mockResolvedValue({
    ok,
    status,
    json: async () => payload,
  })
}

function operationsWithout(id) {
  return AUDIO_CONTRACT_OPERATIONS.filter((operation) => operation.id !== id)
}

describe('useAudioContract', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    resetAudioContract()
  })

  it('starts on the v1 generic offline floor', () => {
    expect(AUDIO_CONTRACT_SCHEMA.endsWith('/v1')).toBe(true)
    expect(OFFLINE_AUDIO_CONTRACT.schema).toBe(AUDIO_CONTRACT_SCHEMA)
    expect(OFFLINE_AUDIO_CONTRACT.execution).toBe('generic')
    expect(OFFLINE_AUDIO_CONTRACT.operations).toEqual([])
    expect(OFFLINE_AUDIO_CONTRACT.task_routing).toEqual({})
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
    expect(audioTaskRequestPath('tts')).toBe('/v1/tasks/run')
    expect(audioTaskDefaultsKey('tts')).toBe('task_defaults')
    expect(audioOperationForTask('tts')).toBeNull()
    expect(audioTaskBodyShape('tts')).toBe('tasks-run')
    expect(audioContractLoaded.value).toBe(false)
  })

  it('maps dataplane /audioapi paths onto same-origin management paths', () => {
    audioContract.value = audioContractFixture()

    expect(audioTaskEndpoint('tts')).toBe('/audioapi/v1/tasks/run')
    expect(audioTaskRequestPath('tts')).toBe('/v1/tasks/run')
    expect(audioTaskRequestPath('brand_new_task')).toBe('/v1/tasks/run')
    expect(managementAudioPath('/audioapi/v1/audio/future')).toBe('/v1/audio/future')
    expect(managementAudioPath('/v1/tasks/stream')).toBe('/v1/tasks/stream')
  })

  it('loads the v1 generic contract and routes every task through tasks_run', async () => {
    const payload = audioContractFixture({ engine_version: 'v1.2.0' })
    vi.stubGlobal('fetch', mockJsonResponse(payload))

    const contract = await fetchAudioContract({ force: true })

    expect(audioContractLoaded.value).toBe(true)
    expect(contract.schema).toBe(AUDIO_CONTRACT_SCHEMA)
    expect(contract.execution).toBe('generic')
    expect(audioContractSchema.value).toBe(AUDIO_CONTRACT_SCHEMA)
    expect(audioContractSchemaMismatch.value).toBe(false)
    expect(audioContractError.value).toBe('')
    expect(audioContractStatus.value).toBe(200)
    expect(contract.engine_version).toBe('v1.2.0')

    for (const task of ['tts', 'asr', 'clon', 'transcribe_details', 'brand_new_task']) {
      expect(audioOperationForTask(task)?.id).toBe('tasks_run')
      expect(audioTaskEndpoint(task)).toBe('/audioapi/v1/tasks/run')
      expect(audioTaskRequestPath(task)).toBe('/v1/tasks/run')
      expect(audioTaskDefaultsKey(task)).toBe('task_defaults')
      expect(audioTaskBodyShape(task)).toBe('tasks-run')
      expect(audioTaskIsGeneric(task)).toBe(true)
    }
    expect(audioEndpointIsGeneric('/audioapi/v1/tasks/run')).toBe(true)
    expect(audioEndpointIsGeneric('/v1/tasks/run')).toBe(true)
    expect(audioEndpointIsGeneric('/v1/audio/speech')).toBe(false)
    expect(audioEndpointIsGeneric('')).toBe(false)
  })

  it('exposes the generic operation envelope fields and SSE events', () => {
    audioContract.value = audioContractFixture()

    expect(audioTaskEnvelopeFields('tts')).toEqual(TASKS_RUN_ENVELOPE_FIELDS)
    expect(audioTaskEnvelopeFields('brand_new_task')).toEqual(TASKS_RUN_ENVELOPE_FIELDS)
    expect(audioTaskSseEvents('asr')).toEqual(['TaskProgressEvent', 'TaskDoneEvent'])
  })

  it('treats absent or empty operation metadata as empty', () => {
    const operations = AUDIO_CONTRACT_OPERATIONS.map((operation) =>
      operation.id === 'tasks_run'
        ? { ...operation, request_envelope_fields: [], sse_events: [] }
        : operation,
    )
    audioContract.value = audioContractFixture({ operations })
    expect(audioTaskEnvelopeFields('tts')).toEqual([])
    expect(audioTaskSseEvents('tts')).toEqual([])

    const withoutMetadata = AUDIO_CONTRACT_OPERATIONS.map((operation) => {
      if (operation.id !== 'tasks_run') return operation
      const row = { ...operation }
      delete row.request_envelope_fields
      delete row.sse_events
      return row
    })
    audioContract.value = audioContractFixture({ operations: withoutMetadata })
    expect(audioTaskEnvelopeFields('tts')).toEqual([])
    expect(audioTaskSseEvents('tts')).toEqual([])

    resetAudioContract()
    expect(audioTaskEnvelopeFields('tts')).toEqual([])
    expect(audioTaskSseEvents('tts')).toEqual([])
  })

  it('returns no task operation when the contract publishes no tasks_run row', () => {
    audioContract.value = audioContractFixture({
      operations: operationsWithout('tasks_run'),
      // A stale routing table must not resurrect a specialized operation.
      taskRouting: { tts: 'speech', asr: 'transcriptions' },
    })

    expect(audioOperationForTask('tts')).toBeNull()
    expect(audioTaskIsGeneric('tts')).toBe(false)
    // The endpoint falls back to the generic Studio route, never a registry op.
    expect(audioTaskEndpoint('tts')).toBe('/audioapi/v1/tasks/run')
    expect(audioTaskRequestPath('tts')).toBe('/v1/tasks/run')
    expect(audioTaskBodyShape('tts')).toBe('tasks-run')
    expect(audioTaskDefaultsKey('tts')).toBe('task_defaults')
  })

  it('exposes the generic stream operation, path, and envelope fields', () => {
    audioContract.value = audioContractFixture()

    expect(audioStreamOperation()?.id).toBe('tasks_stream')
    expect(audioStreamOperation()?.body_shape).toBe('tasks-run')
    expect(audioTaskStreamRequestPath()).toBe('/v1/tasks/stream')
    expect(audioStreamEnvelopeFields()).toEqual(TASKS_STREAM_ENVELOPE_FIELDS)
    // The stream row is a transport variant, never a task route.
    expect(audioOperationForTask('tts')?.id).toBe('tasks_run')
  })

  it('prefers the native /v1/tasks/stream path and falls back to the operation id', () => {
    audioContract.value = audioContractFixture({
      operations: [
        AUDIO_CONTRACT_OPERATIONS[0],
        {
          ...AUDIO_CONTRACT_OPERATIONS[1],
          id: 'tasks_stream_moved',
          studio_path: '/audioapi/v1/tasks/stream',
        },
        {
          ...AUDIO_CONTRACT_OPERATIONS[1],
          id: 'tasks_stream_legacy',
          native_path: '/v1/legacy/tasks/stream',
          studio_path: '/v1/legacy/tasks/stream',
        },
      ],
    })

    // The row carrying the native path wins even when its id/path moved.
    expect(audioStreamOperation()?.id).toBe('tasks_stream_moved')
    // Dataplane /audioapi paths are rewritten to the management origin.
    expect(audioTaskStreamRequestPath()).toBe('/v1/tasks/stream')
    expect(audioStreamEnvelopeFields()).toEqual(TASKS_STREAM_ENVELOPE_FIELDS)

    // Without the native path, the operation id resolves the moved transport.
    audioContract.value = audioContractFixture({
      operations: [
        AUDIO_CONTRACT_OPERATIONS[0],
        {
          ...AUDIO_CONTRACT_OPERATIONS[1],
          native_path: '/v1/future/tasks/stream',
          studio_path: '/v1/future/tasks/stream',
          request_envelope_fields: ['model', 'request', 'stream_format'],
        },
      ],
    })
    expect(audioStreamOperation()?.id).toBe('tasks_stream')
    expect(audioTaskStreamRequestPath()).toBe('/v1/future/tasks/stream')
    expect(audioStreamEnvelopeFields()).toEqual(['model', 'request', 'stream_format'])
  })

  it('reports no stream operation and empty metadata on the offline floor', () => {
    audioContract.value = audioContractFixture({
      operations: operationsWithout('tasks_stream'),
    })
    expect(audioStreamOperation()).toBeNull()
    expect(audioTaskStreamRequestPath()).toBe('/v1/tasks/stream')
    expect(audioStreamEnvelopeFields()).toEqual([])

    resetAudioContract()
    expect(audioStreamOperation()).toBeNull()
    expect(audioTaskStreamRequestPath()).toBe('/v1/tasks/stream')
    expect(audioStreamEnvelopeFields()).toEqual([])
  })

  it('requests the composed contract with the session auth header', async () => {
    const fetchMock = mockJsonResponse(audioContractFixture())
    vi.stubGlobal('fetch', fetchMock)
    await fetchAudioContract({ force: true })

    expect(audioContractPath()).toBe('/api/engines/audio_cpp/audio/contract')
    expect(fetchMock).toHaveBeenCalledWith(
      audioContractPath(),
      expect.objectContaining({ credentials: 'include' }),
    )
    expect(fetchMock.mock.calls[0][1].headers.get('Authorization')).toBe('Bearer local')
  })

  it('rewrites any per-model policy to the generic task route', () => {
    audioContract.value = audioContractFixture()

    expect(
      audioExecutionPolicy({
        operation_id: 'speech',
        api_endpoint: '/v1/audio/speech',
        body_shape: 'openai-json',
      }),
    ).toEqual({
      operation_id: 'tasks_run',
      api_endpoint: '/audioapi/v1/tasks/run',
      body_shape: 'tasks-run',
    })

    resetAudioContract()
    expect(audioExecutionPolicy(null)).toEqual({
      operation_id: 'tasks_run',
      api_endpoint: OFFLINE_AUDIO_CONTRACT.generic_studio_path,
      body_shape: 'tasks-run',
    })
  })

  it('keeps the offline floor and records a v0 schema mismatch', async () => {
    const legacySchema = AUDIO_CONTRACT_SCHEMA.replace('/v1', '/v0')
    vi.stubGlobal('fetch', mockJsonResponse({ ...audioContractFixture(), schema: legacySchema }))

    await fetchAudioContract({ force: true })

    expect(audioContractLoaded.value).toBe(false)
    expect(audioContractSchemaMismatch.value).toBe(true)
    expect(audioContractSchema.value).toBe(legacySchema)
    expect(audioContractStatus.value).toBe(200)
    expect(audioContractError.value).toContain('schema mismatch')
    expect(audioContractError.value).toContain(AUDIO_CONTRACT_SCHEMA)
    expect(audioContractError.value).toContain(legacySchema)
    expect(audioContract.value.schema).toBe(AUDIO_CONTRACT_SCHEMA)
    expect(audioContract.value.operations).toEqual([])
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
  })

  it('records any unknown schema as a mismatch', async () => {
    const mismatchedSchema = AUDIO_CONTRACT_SCHEMA.replace('/v1', '/v99')
    vi.stubGlobal(
      'fetch',
      mockJsonResponse({ ...audioContractFixture(), schema: mismatchedSchema }),
    )

    await fetchAudioContract({ force: true })

    expect(audioContractLoaded.value).toBe(false)
    expect(audioContractSchemaMismatch.value).toBe(true)
    expect(audioContractSchema.value).toBe(mismatchedSchema)
    expect(audioContractError.value).toContain(mismatchedSchema)
    expect(audioContract.value.schema).toBe(AUDIO_CONTRACT_SCHEMA)
  })

  it('treats a v1 payload without generic execution as unavailable', async () => {
    const payload = audioContractFixture()
    delete payload.execution
    vi.stubGlobal('fetch', mockJsonResponse(payload))

    await fetchAudioContract({ force: true })

    expect(audioContractLoaded.value).toBe(false)
    expect(audioContractSchemaMismatch.value).toBe(false)
    expect(audioContractStatus.value).toBe(200)
    expect(audioContractError.value).toContain('does not declare generic execution')
    expect(audioContract.value.operations).toEqual([])
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
  })

  it('rejects a v1 payload with a specialized execution mode', async () => {
    const payload = { ...audioContractFixture(), execution: 'registry' }
    vi.stubGlobal('fetch', mockJsonResponse(payload))

    await fetchAudioContract({ force: true })

    expect(audioContractLoaded.value).toBe(false)
    expect(audioContractError.value).toContain('received registry')
    expect(audioContract.value.operations).toEqual([])
  })

  it('keeps the offline floor and the 409 status when no contract exists', async () => {
    vi.stubGlobal(
      'fetch',
      mockJsonResponse(
        { detail: 'No composed audio.cpp contract is available.' },
        { ok: false, status: 409 },
      ),
    )

    await fetchAudioContract({ force: true })

    expect(audioContractLoaded.value).toBe(false)
    expect(audioContractStatus.value).toBe(409)
    expect(audioContractError.value).toContain('No composed audio.cpp contract')
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
  })

  it('distinguishes a 500 from a transport failure', async () => {
    vi.stubGlobal(
      'fetch',
      mockJsonResponse({ detail: 'contract composer crashed' }, { ok: false, status: 500 }),
    )
    await fetchAudioContract({ force: true })
    expect(audioContractStatus.value).toBe(500)
    expect(audioContractError.value).toBe('contract composer crashed')

    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    await fetchAudioContract({ force: true })
    expect(audioContractStatus.value).toBe(0)
    expect(audioContractError.value).toBe('Failed to fetch')
  })

  it('drops the previous composed routing when a forced refetch fails', async () => {
    vi.stubGlobal('fetch', mockJsonResponse(audioContractFixture()))
    await fetchAudioContract({ force: true })
    expect(audioOperationForTask('tts')?.id).toBe('tasks_run')

    vi.stubGlobal(
      'fetch',
      mockJsonResponse({ detail: 'no active version' }, { ok: false, status: 409 }),
    )
    await fetchAudioContract({ force: true })

    // Stale task_routing/operations must not linger after the failed reload.
    expect(audioContractLoaded.value).toBe(false)
    expect(audioContractStatus.value).toBe(409)
    expect(audioContract.value.operations).toEqual([])
    expect(audioContract.value.task_routing).toEqual({})
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
  })

  it('deduplicates concurrent fetches', async () => {
    const fetchMock = mockJsonResponse(audioContractFixture({ engine_version: 'v-dedup' }))
    vi.stubGlobal('fetch', fetchMock)
    const [a, b] = await Promise.all([fetchAudioContract(), fetchAudioContract()])
    expect(a).toBe(b)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('resets every singleton between tests', async () => {
    vi.stubGlobal('fetch', mockJsonResponse(audioContractFixture()))
    await fetchAudioContract({ force: true })
    expect(audioContractLoaded.value).toBe(true)

    resetAudioContract()

    expect(audioContractLoaded.value).toBe(false)
    expect(audioContract.value.operations).toEqual([])
    expect(audioContractError.value).toBe('')
    expect(audioContractStatus.value).toBe(0)
    expect(audioContractSchemaMismatch.value).toBe(false)
    expect(audioTaskEndpoint('tts')).toBe(OFFLINE_AUDIO_CONTRACT.generic_studio_path)
  })
})
