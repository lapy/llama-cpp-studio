import { describe, it, expect } from 'vitest'
import { cancelEndpointForTask } from './useTaskCancelEndpoint.js'
import { DECLARED_CANCEL_ENDPOINTS_BY_ENGINE } from '../engines/registry.js'
import { REAL_TASK_FIXTURES } from '@/test-fixtures/taskFixtures.js'

describe('cancelEndpointForTask', () => {
  it.each(REAL_TASK_FIXTURES)('routes $label to $cancelEndpoint', ({ task, cancelEndpoint }) => {
    expect(cancelEndpointForTask(task)).toBe(cancelEndpoint)
  })

  it('returns null when cancel is unavailable', () => {
    expect(cancelEndpointForTask({ type: 'unknown' })).toBeNull()
    expect(cancelEndpointForTask(null)).toBeNull()
  })

  it('routes manifest catalog install tasks to the catalog cancel endpoint', () => {
    expect(cancelEndpointForTask({ type: 'model_catalog_install', task_id: 'task-1' })).toBe(
      '/api/model-catalog/tasks/task-1/cancel',
    )
  })

  it('declares the audio.cpp cancel path on the descriptor, not in the composable', () => {
    // R79: audio.cpp declares its own engine-scoped cancel endpoint (the
    // generic lifecycle route) rather than relying on the legacy build
    // fallback; the declaration stays descriptor data.
    expect(DECLARED_CANCEL_ENDPOINTS_BY_ENGINE).toEqual({
      audio_cpp: '/api/engines/audio_cpp/cancel',
    })
    expect(cancelEndpointForTask({ type: 'build', metadata: { engine: 'audio_cpp' } })).toBe(
      '/api/engines/audio_cpp/cancel',
    )
    // An engine with no declaration and no generic verb falls back to the
    // type-level legacy endpoint; a custom manager has no cancel URL at all.
    expect(cancelEndpointForTask({ type: 'build', metadata: { engine: 'custom_engine' } })).toBe(
      '/api/engines/llama_cpp/cancel',
    )
    expect(cancelEndpointForTask({ type: 'build', metadata: { manager: 'custom_manager' } })).toBe(
      '/api/engines/llama_cpp/cancel',
    )
  })
})
