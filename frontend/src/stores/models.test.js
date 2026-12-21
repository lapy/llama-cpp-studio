import { describe, it, expect, beforeEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import axios from 'axios'

const invalidateRuntimePlan = vi.fn()
const fetchRuntimePlanState = vi.fn()

vi.mock('axios', () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    delete: vi.fn(),
  },
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => ({
    invalidateRuntimePlan,
    fetchRuntimePlanState,
  }),
}))

import { useModelStore } from './models.js'

describe('models store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    invalidateRuntimePlan.mockReset()
    fetchRuntimePlanState.mockReset()
    vi.mocked(axios.get).mockReset()
    vi.mocked(axios.post).mockReset()
    vi.mocked(axios.put).mockReset()
    vi.mocked(axios.delete).mockReset()
  })

  it('fetchModels populates grouped models and flattened quantizations', async () => {
    vi.mocked(axios.get).mockResolvedValue({
      data: [
        {
          huggingface_id: 'org/model',
          base_model_name: 'Model',
          model_type: 'llama',
          pipeline_tag: 'text-generation',
          is_embedding_model: false,
          quantizations: [
            {
              id: 'm1',
              quantization: 'Q4_K_M',
              downloaded_at: '2026-01-01T00:00:00Z',
              is_active: true,
            },
          ],
        },
      ],
    })

    const store = useModelStore()
    await store.fetchModels()

    expect(store.models).toHaveLength(1)
    expect(store.allQuantizations).toHaveLength(1)
    expect(store.allQuantizations[0]).toMatchObject({
      id: 'm1',
      base_model_name: 'Model',
      huggingface_id: 'org/model',
      model_type: 'llama',
      pipeline_tag: 'text-generation',
    })
    expect(store.downloadedModels).toHaveLength(1)
    expect(store.runningModels).toHaveLength(1)
  })

  it('keeps loaded models when a later refresh fails', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.mocked(axios.get).mockResolvedValueOnce({
      data: [{ huggingface_id: 'org/model', quantizations: [{ id: 'm1' }] }],
    })
    const store = useModelStore()
    await store.fetchModels()

    vi.mocked(axios.get).mockRejectedValueOnce(
      Object.assign(new Error('unavailable'), {
        response: { data: { detail: 'unavailable' } },
      }),
    )
    await expect(store.fetchModels()).rejects.toThrow('unavailable')

    expect(store.models).toHaveLength(1)
    expect(store.modelsStale).toBe(true)
    expect(store.modelsError).toBe('unavailable')
    expect(store.loading).toBe(false)
  })

  it('updateModelConfig notifies stale state immediately', async () => {
    vi.mocked(axios.put).mockResolvedValue({ data: {} })
    fetchRuntimePlanState.mockResolvedValue({ applicable: true, stale: true })

    const store = useModelStore()
    await store.updateModelConfig('org/model', { engine: 'llama_cpp' })

    expect(axios.put).toHaveBeenCalledWith('/api/models/org%2Fmodel/config', {
      engine: 'llama_cpp',
    })
    expect(invalidateRuntimePlan).toHaveBeenCalledTimes(1)
    expect(fetchRuntimePlanState).toHaveBeenCalledTimes(1)
  })

  it('deleteModel refetches models and marks stale', async () => {
    vi.mocked(axios.delete).mockResolvedValue({ data: {} })
    vi.mocked(axios.get).mockResolvedValue({ data: [] })
    fetchRuntimePlanState.mockResolvedValue({ applicable: true, stale: true })

    const store = useModelStore()
    await store.deleteModel('org/model')

    expect(axios.delete).toHaveBeenCalledWith('/api/models/org%2Fmodel', { params: {} })
    expect(axios.get).toHaveBeenCalledWith('/api/models')
    expect(invalidateRuntimePlan).toHaveBeenCalledTimes(1)
  })

  it('searchModels clears results and loading on failure', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.mocked(axios.post).mockRejectedValue(new Error('search down'))

    const store = useModelStore()
    await expect(store.searchModels('qwen')).rejects.toThrow('search down')

    expect(store.searchLoading).toBe(false)
    expect(store.searchResults).toEqual([])
  })

  it('searchCatalog ignores stale responses from superseded searches', async () => {
    let resolveSlow
    const slowPromise = new Promise((resolve) => {
      resolveSlow = () =>
        resolve({
          data: {
            items: [{ id: 'stale' }],
            total: 1,
            page: 1,
            has_more: false,
          },
        })
    })
    const freshData = {
      items: [{ id: 'fresh' }],
      total: 1,
      page: 1,
      has_more: false,
      provider_status: {},
    }

    vi.mocked(axios.post)
      .mockImplementationOnce(() => slowPromise)
      .mockResolvedValueOnce({ data: freshData })

    const store = useModelStore()
    const first = store.searchCatalog('old')
    const second = store.searchCatalog('new')
    await second
    resolveSlow()
    await first

    expect(store.searchLastQuery).toBe('new')
    expect(store.searchResults).toEqual([{ id: 'fresh' }])
    expect(store.searchLoading).toBe(false)
  })

  it('searchCatalog ignores a stale rejection after a newer search succeeds', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    let rejectSlow
    const slow = new Promise((_resolve, reject) => {
      rejectSlow = reject
    })
    vi.mocked(axios.post)
      .mockImplementationOnce(() => slow)
      .mockResolvedValueOnce({ data: { items: [{ id: 'fresh' }], total: 1, page: 1 } })

    const store = useModelStore()
    const first = store.searchCatalog('old')
    const second = store.searchCatalog('new')
    await second
    rejectSlow(new Error('old request failed'))
    await expect(first).resolves.toBeNull()

    expect(store.searchError).toBeNull()
    expect(store.searchResults).toEqual([{ id: 'fresh' }])
  })

  it('clearSearchState invalidates an in-flight catalog request', async () => {
    let resolveSearch
    vi.mocked(axios.post).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveSearch = resolve
        }),
    )

    const store = useModelStore()
    const pending = store.searchCatalog('stale')
    store.clearSearchState()
    expect(store.searchLoading).toBe(false)

    resolveSearch({
      data: { items: [{ id: 'stale' }], total: 1, page: 1, has_more: false },
    })
    await expect(pending).resolves.toBeNull()

    expect(store.searchResults).toEqual([])
    expect(store.catalogResults).toEqual([])
    expect(store.searchLastQuery).toBe('')
    expect(store.searchHasSearched).toBe(false)
    expect(store.catalogTotal).toBe(0)
    expect(store.searchError).toBeNull()
  })

  it('does not report a failed follow-up read as a failed start or stop', async () => {
    const store = useModelStore()
    vi.mocked(axios.post).mockResolvedValue({ data: { accepted: true } })
    vi.mocked(axios.get).mockRejectedValue(new Error('catalog unavailable'))

    await expect(store.startModel('m1')).resolves.toEqual({ accepted: true })
    expect(store.modelsError).toBe('catalog unavailable')
    await expect(store.stopModel('m1')).resolves.toBeUndefined()
    expect(axios.post).toHaveBeenCalledTimes(2)
  })

  it('fetches safetensors models and quantization sizes from live routes', async () => {
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/models/safetensors') {
        return Promise.resolve({ data: [{ huggingface_id: 'org/repo' }] })
      }
      throw new Error(`Unexpected GET ${url}`)
    })
    vi.mocked(axios.post).mockImplementation((url) => {
      if (url === '/api/models/quantization-sizes') {
        return Promise.resolve({
          data: {
            quantizations: {
              Q4_K_M: { filename: 'model-Q4_K_M.gguf', size: 123 },
            },
          },
        })
      }
      throw new Error(`Unexpected POST ${url}`)
    })

    const store = useModelStore()
    await store.fetchSafetensorsModels()
    const sizes = await store.getQuantizationSizes('org/repo', {
      Q4_K_M: { filename: 'model-Q4_K_M.gguf' },
    })

    expect(store.safetensorsModels).toEqual([{ huggingface_id: 'org/repo' }])
    expect(sizes).toEqual({
      Q4_K_M: { filename: 'model-Q4_K_M.gguf', size: 123 },
    })
  })

  it('reference audio helpers call live routes and mark stale', async () => {
    vi.mocked(axios.get).mockResolvedValue({
      data: {
        items: [
          {
            path: '/app/data/models/audio-cpp/reference-audio/audio-model/refs/voice.wav',
            relative_path: 'refs/voice.wav',
            display_path: 'refs/voice.wav',
            filename: 'voice.wav',
            size_bytes: 10,
            used_by: [],
          },
        ],
      },
    })
    vi.mocked(axios.post).mockResolvedValue({
      data: {
        path: '/app/data/models/audio-cpp/reference-audio/audio-model/refs/voice.wav',
        relative_path: 'refs/voice.wav',
        display_path: 'refs/voice.wav',
        filename: 'voice.wav',
        size_bytes: 10,
      },
    })
    vi.mocked(axios.delete).mockResolvedValue({ data: { ok: true } })

    const store = useModelStore()
    const listed = await store.listReferenceAudio('audio/model')
    const uploaded = await store.uploadReferenceAudio(
      'audio/model',
      new File(['wav'], 'voice.wav', { type: 'audio/wav' }),
    )
    await store.deleteReferenceAudio('audio/model', 'voice.wav')

    expect(listed).toEqual([
      {
        path: '/app/data/models/audio-cpp/reference-audio/audio-model/refs/voice.wav',
        relative_path: 'refs/voice.wav',
        display_path: 'refs/voice.wav',
        filename: 'voice.wav',
        size_bytes: 10,
        used_by: [],
      },
    ])
    expect(uploaded.path).toBe(
      '/app/data/models/audio-cpp/reference-audio/audio-model/refs/voice.wav',
    )
    expect(axios.get).toHaveBeenCalledWith('/api/models/audio%2Fmodel/reference-audio')
    expect(axios.post).toHaveBeenCalledWith(
      '/api/models/audio%2Fmodel/reference-audio',
      expect.any(FormData),
      { headers: { 'Content-Type': 'multipart/form-data' } },
    )
    expect(axios.delete).toHaveBeenCalledWith('/api/models/audio%2Fmodel/reference-audio/voice.wav')
    expect(invalidateRuntimePlan).toHaveBeenCalled()
  })

  it('posts mmproj and mtp companions when downloading a GGUF bundle', async () => {
    vi.mocked(axios.post).mockResolvedValue({ data: { task_id: 't1' } })

    const store = useModelStore()
    const result = await store.downloadGgufBundle(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      'mmproj-F16.gguf',
      50,
      'MTP/mtp-model-Q8_0.gguf',
      80,
    )

    expect(result).toEqual({ task_id: 't1' })
    expect(axios.post).toHaveBeenCalledWith('/api/models/gguf/download-bundle', {
      huggingface_id: 'org/model',
      quantization: 'Q4_K_M',
      files: [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      pipeline_tag: 'text-generation',
      mmproj_filename: 'mmproj-F16.gguf',
      mmproj_size: 50,
      mtp_filename: 'MTP/mtp-model-Q8_0.gguf',
      mtp_size: 80,
      dflash_filename: null,
      dflash_size: 0,
      dspark_filename: null,
      dspark_size: 0,
    })
  })

  it('posts companion updates for projector and MTP drafts', async () => {
    vi.mocked(axios.post).mockImplementation((url, body) => {
      if (url === '/api/models/org--model--Q4_K_M/projector') {
        return Promise.resolve({ data: { applied: true, mmproj_filename: body.mmproj_filename } })
      }
      if (url === '/api/models/org--model--Q4_K_M/mtp') {
        return Promise.resolve({ data: { applied: true, mtp_filename: body.mtp_filename } })
      }
      if (url === '/api/models/org--model--Q4_K_M/dflash') {
        return Promise.resolve({ data: { applied: true, dflash_filename: body.dflash_filename } })
      }
      throw new Error(`Unexpected POST ${url}`)
    })

    const store = useModelStore()
    const projector = await store.updateModelProjector('org--model--Q4_K_M', 'mmproj-F32.gguf', 90)
    const mtp = await store.updateModelMtp('org--model--Q4_K_M', 'MTP/mtp-model-Q4_0.gguf', 40)
    const dflash = await store.updateModelDflash(
      'org--model--Q4_K_M',
      'laguna-s-2.1-DFlash-BF16.gguf',
      2200,
    )

    expect(projector).toEqual({ applied: true, mmproj_filename: 'mmproj-F32.gguf' })
    expect(mtp).toEqual({ applied: true, mtp_filename: 'MTP/mtp-model-Q4_0.gguf' })
    expect(dflash).toEqual({ applied: true, dflash_filename: 'laguna-s-2.1-DFlash-BF16.gguf' })
    expect(axios.post).toHaveBeenCalledWith('/api/models/org--model--Q4_K_M/projector', {
      mmproj_filename: 'mmproj-F32.gguf',
      total_bytes: 90,
    })
    expect(axios.post).toHaveBeenCalledWith('/api/models/org--model--Q4_K_M/mtp', {
      mtp_filename: 'MTP/mtp-model-Q4_0.gguf',
      total_bytes: 40,
    })
    expect(axios.post).toHaveBeenCalledWith('/api/models/org--model--Q4_K_M/dflash', {
      dflash_filename: 'laguna-s-2.1-DFlash-BF16.gguf',
      total_bytes: 2200,
    })
    expect(invalidateRuntimePlan).toHaveBeenCalled()
  })

  it('supports group deletion, projector updates, token refresh, and search reset', async () => {
    vi.mocked(axios.post).mockImplementation((url, body) => {
      if (url === '/api/models/delete-group') {
        return Promise.resolve({ data: { ok: true } })
      }
      if (url === '/api/models/org%2Frepo/projector') {
        return Promise.resolve({ data: { mmproj_filename: body.mmproj_filename } })
      }
      if (url === '/api/models/huggingface-token') {
        return Promise.resolve({ data: { ok: true } })
      }
      throw new Error(`Unexpected POST ${url}`)
    })
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/models') {
        return Promise.resolve({ data: [] })
      }
      if (url === '/api/models/huggingface-token') {
        return Promise.resolve({
          data: {
            has_token: true,
            token_preview: 'hf_xxxx...',
            from_environment: false,
          },
        })
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useModelStore()
    store.searchQuery = 'before'
    store.searchLastQuery = 'before'
    store.searchHasSearched = true
    store.searchResults = [{ id: 1 }]

    await store.deleteModelGroup('org/repo')
    const projector = await store.updateModelProjector('org/repo', 'mmproj.gguf', 123)
    const tokenSet = await store.setHuggingfaceToken('hf_secret_value')
    const tokenCleared = await store.clearHuggingfaceToken()
    store.clearSearchState()

    expect(projector).toEqual({ mmproj_filename: 'mmproj.gguf' })
    expect(tokenSet).toEqual({ ok: true })
    expect(tokenCleared).toEqual({ ok: true })
    expect(store.hasHuggingfaceToken).toBe(true)
    expect(store.huggingfaceToken).toBe('hf_xxxx...')
    expect(store.searchQuery).toBe('')
    expect(store.searchLastQuery).toBe('')
    expect(store.searchHasSearched).toBe(false)
    expect(store.searchResults).toEqual([])
    expect(invalidateRuntimePlan).toHaveBeenCalled()
  })
})
