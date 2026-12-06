/**
 * R95: the build-options catalog fetch dispatches on the engine's DECLARED
 * `buildOptionsPath` instead of engine-id branches in the views. Engines
 * rendered by the generic panel read the engine-scoped generic catalog; the
 * declared path stays the fallback for an engine without that surface.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import axios from 'axios'
import { useEnginesStore } from '../engines.js'
import { buildOptionsPath } from '../../engines/registry.js'

vi.mock('axios', () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    delete: vi.fn(),
  },
}))

describe('build-options dispatch', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  it('declares a catalog path for the engines that have one', () => {
    expect(buildOptionsPath('llama_cpp')).toBe('/api/engines/llama_cpp/build-options')
    expect(buildOptionsPath('ik_llama')).toBe('/api/engines/ik_llama/build-options')
    expect(buildOptionsPath('audio_cpp')).toBe('/api/engines/audio_cpp/build-options')
    expect(buildOptionsPath('unsloth_llama')).toBeNull()
    expect(buildOptionsPath('not-an-engine')).toBeNull()
  })

  it('fetches the generic catalog for generic-panel engines', async () => {
    const store = useEnginesStore()
    for (const engineId of ['llama_cpp', 'ik_llama', 'audio_cpp']) {
      axios.get.mockResolvedValueOnce({ data: { categories: [] } })
      await store.fetchBuildOptionsForEngine(engineId)
      expect(axios.get, engineId).toHaveBeenCalledWith(`/api/engines/${engineId}/build-options`)
    }
  })

  it('routes the audio compat wrapper through the generic catalog too', async () => {
    const store = useEnginesStore()
    axios.get.mockResolvedValueOnce({ data: { categories: ['audio'] } })
    const result = await store.fetchAudioCppBuildOptions()
    expect(axios.get).toHaveBeenCalledWith('/api/engines/audio_cpp/build-options')
    expect(result).toEqual({ categories: ['audio'] })
  })
})
