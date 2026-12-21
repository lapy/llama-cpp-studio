import { describe, it, expect, beforeEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import axios from 'axios'
import { useEnginesStore } from './engines.js'

vi.mock('axios', () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    delete: vi.fn(),
  },
}))

describe('engines store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.mocked(axios.get).mockReset()
    vi.mocked(axios.post).mockReset()
    vi.mocked(axios.put).mockReset()
    vi.mocked(axios.delete).mockReset()
  })

  it('fetchLlamaVersions partitions rows by repository_source', async () => {
    vi.mocked(axios.get).mockResolvedValue({
      data: [
        { id: 'a', repository_source: 'llama.cpp', version: '1' },
        { id: 'b', repository_source: 'ik_llama.cpp', version: '2' },
        { id: 'c', repository_source: 'LMDeploy', version: '3' },
        { id: 'd', repository_source: 'SGLang', version: '4' },
        { id: 'e', repository_source: 'SGLang-V100', version: '5' },
        { id: 'f', repository_source: 'vLLM', version: '6' },
        { id: 'g', repository_source: 'Unsloth llama.cpp', version: '7' },
      ],
    })

    const store = useEnginesStore()
    await store.fetchLlamaVersions()

    expect(store.llamaVersions).toHaveLength(1)
    expect(store.llamaVersions[0].id).toBe('a')
    expect(store.ikLlamaVersions).toHaveLength(1)
    expect(store.lmdeployVersions).toHaveLength(1)
    expect(store.sglangVersions[0].id).toBe('d')
    expect(store.sglangV100Versions[0].id).toBe('e')
    expect(store.vllmVersions[0].id).toBe('f')
    expect(store.unslothLlamaVersions[0].id).toBe('g')
    expect(axios.get).toHaveBeenCalledWith('/api/engine-versions')
  })

  it('uses the dedicated upstream and V100 SGLang endpoints', async () => {
    vi.mocked(axios.get).mockResolvedValue({ data: { installed: true } })
    vi.mocked(axios.post).mockResolvedValue({ data: { task_id: 'install_sglang' } })

    const store = useEnginesStore()
    await store.fetchSglangStatus('sglang_v100')
    await store.installSglangFromSource('sglang_v100', {
      repo_url: 'https://github.com/haohervchb/sglang-V100.git',
      branch: 'main',
    })

    expect(axios.get).toHaveBeenCalledWith('/api/engines/sglang_v100/status')
    expect(axios.post).toHaveBeenCalledWith('/api/engines/sglang_v100/install-source', {
      repo_url: 'https://github.com/haohervchb/sglang-V100.git',
      branch: 'main',
    })
    expect(store.engineStatusById.sglang_v100).toEqual({ installed: true })
  })

  it('uses the vanilla vLLM endpoints', async () => {
    vi.mocked(axios.get).mockResolvedValue({ data: { installed: true } })
    vi.mocked(axios.post).mockResolvedValue({ data: { task_id: 'install_vllm' } })

    const store = useEnginesStore()
    await store.fetchSglangStatus('vllm')
    await store.installSglang('vllm', { version: '0.17.0' })

    expect(axios.get).toHaveBeenCalledWith('/api/engines/vllm/status')
    expect(axios.post).toHaveBeenCalledWith('/api/engines/vllm/install', { version: '0.17.0' })
    expect(store.engineStatusById.vllm).toEqual({ installed: true })
  })

  it('retryVersion posts the engine-scoped version path and refreshes', async () => {
    vi.mocked(axios.post).mockResolvedValue({ data: { retry: true } })
    vi.mocked(axios.get).mockResolvedValue({ data: [] })
    const store = useEnginesStore()
    await store.retryVersion('llama_cpp:source-main-fail')
    expect(axios.post).toHaveBeenCalledWith(
      '/api/engines/llama_cpp/versions/llama_cpp%3Asource-main-fail/retry',
    )
    expect(axios.get).toHaveBeenCalledWith('/api/engine-versions')
  })

  it('cancelSourceBuild posts task id', async () => {
    vi.mocked(axios.post).mockResolvedValue({ data: { ok: true } })
    const store = useEnginesStore()
    await store.cancelSourceBuild('task-xyz')
    // Deliberate flip: generic cancel route (shared BuildTaskManager, so
    // the engine id is routing only); payload bytes unchanged.
    expect(axios.post).toHaveBeenCalledWith('/api/engines/llama_cpp/cancel', {
      task_id: 'task-xyz',
    })
  })

  it('syncVersion posts the engine-scoped version path', async () => {
    vi.mocked(axios.post).mockResolvedValue({ data: { status: 'started' } })
    const store = useEnginesStore()
    await store.syncVersion('llama_cpp:source-main')
    expect(axios.post).toHaveBeenCalledWith(
      '/api/engines/llama_cpp/versions/llama_cpp%3Asource-main/sync',
    )
  })

  it('saveVersionBuildConfig puts cmake config and refreshes', async () => {
    vi.mocked(axios.put).mockResolvedValue({ data: { ok: true } })
    vi.mocked(axios.get).mockResolvedValue({ data: [] })
    const store = useEnginesStore()
    await store.saveVersionBuildConfig('llama_cpp:source-main', { cuda: true })
    expect(axios.put).toHaveBeenCalledWith(
      '/api/engines/llama_cpp/versions/llama_cpp%3Asource-main/build-config',
      { build_config: { cuda: true } },
    )
    expect(axios.get).toHaveBeenCalledWith('/api/engine-versions')
  })

  it('saveVersionBuildConfig works for audio.cpp versions', async () => {
    vi.mocked(axios.put).mockResolvedValue({ data: { ok: true, engine: 'audio_cpp' } })
    vi.mocked(axios.get).mockResolvedValue({ data: [] })
    const store = useEnginesStore()
    await store.saveVersionBuildConfig('audio_cpp:source-main', { cuda: true, backend: 'cuda' })
    expect(axios.put).toHaveBeenCalledWith(
      '/api/engines/audio_cpp/versions/audio_cpp%3Asource-main/build-config',
      { build_config: { cuda: true, backend: 'cuda' } },
    )
  })

  it('deleteVersion deletes the engine-scoped version with query confirmations', async () => {
    vi.mocked(axios.delete).mockResolvedValue({ data: { ok: true } })
    vi.mocked(axios.get).mockImplementation(async (url) =>
      url === '/api/engine-versions' ? { data: [] } : { data: { applicable: false, stale: false } },
    )
    const store = useEnginesStore()
    await store.deleteVersion('llama_cpp:source-main', {
      retire_launch_references: true,
      confirm_operation_id: 'op-1',
      confirm_state: 'tok-1',
      ignored: '',
    })
    expect(axios.delete).toHaveBeenCalledWith(
      '/api/engines/llama_cpp/versions/llama_cpp%3Asource-main',
      {
        params: {
          retire_launch_references: true,
          confirm_operation_id: 'op-1',
          confirm_state: 'tok-1',
        },
      },
    )
    expect(axios.get).toHaveBeenCalledWith('/api/engine-versions')
  })

  it('derives the owning engine from the version id for version actions', async () => {
    vi.mocked(axios.get).mockResolvedValue({ data: {} })
    const store = useEnginesStore()
    // Known descriptor prefix wins.
    await store.verifyLlamaVersion('audio_cpp:source-main')
    expect(axios.get).toHaveBeenLastCalledWith(
      '/api/engines/audio_cpp/versions/audio_cpp%3Asource-main/verify',
    )
    // Legacy plain ids keep the shared llama.cpp root.
    await store.verifyLlamaVersion('b7600')
    expect(axios.get).toHaveBeenLastCalledWith('/api/engines/llama_cpp/versions/b7600/verify')
    // Unknown prefix: the row's repository_source names the engine, matched by
    // the row id or by its bare version name.
    store.engineVersionsById.sglang_v100 = [
      { id: 'v100-2026', version: '2026-01-02', repository_source: 'SGLang-V100' },
    ]
    await store.verifyLlamaVersion('v100-2026')
    expect(axios.get).toHaveBeenLastCalledWith('/api/engines/sglang_v100/versions/v100-2026/verify')
    await store.verifyLlamaVersion('2026-01-02')
    expect(axios.get).toHaveBeenLastCalledWith(
      '/api/engines/sglang_v100/versions/2026-01-02/verify',
    )
  })

  it('fetchRuntimePlanState deduplicates concurrent requests', async () => {
    let resolveStale
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/runtime/stale') {
        return new Promise((resolve) => {
          resolveStale = resolve
        })
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useEnginesStore()
    const first = store.fetchRuntimePlanState()
    const second = store.fetchRuntimePlanState()

    expect(axios.get).toHaveBeenCalledTimes(1)

    resolveStale({ data: { applicable: true, stale: true } })
    const [firstResult, secondResult] = await Promise.all([first, second])

    expect(firstResult).toEqual({ applicable: true, stale: true })
    expect(secondResult).toEqual({ applicable: true, stale: true })
    expect(store.runtimePlanState).toEqual({ applicable: true, stale: true })
  })

  it('local stale mark wins over an older in-flight stale fetch', async () => {
    let resolveStale
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/runtime/stale') {
        return new Promise((resolve) => {
          resolveStale = resolve
        })
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useEnginesStore()
    const pending = store.fetchRuntimePlanState()
    store.invalidateRuntimePlan()

    expect(store.runtimePlanState).toEqual({ applicable: true, stale: true })

    resolveStale({ data: { applicable: true, stale: false } })
    await pending

    expect(store.runtimePlanState).toEqual({ applicable: true, stale: true })
  })

  it('activateVersion refreshes lmdeploy state for lmdeploy versions', async () => {
    vi.mocked(axios.post).mockResolvedValue({ data: { ok: true } })
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/engine-versions') {
        return Promise.resolve({ data: [] })
      }
      if (url === '/api/engines/lmdeploy/status') {
        return Promise.resolve({ data: { installed: true } })
      }
      if (url === '/api/runtime/stale') {
        return Promise.resolve({ data: { applicable: true, stale: false } })
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useEnginesStore()
    await store.activateVersion('lmdeploy:v1')

    expect(axios.post).toHaveBeenCalledWith('/api/engines/lmdeploy/versions/lmdeploy%3Av1/activate')
    expect(axios.get).toHaveBeenCalledWith('/api/engines/lmdeploy/status')
    expect(store.engineStatusById.lmdeploy).toEqual({ installed: true })
  })

  it('fetchSystemStatus rethrows failures and clears loading', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/status') {
        return Promise.reject(new Error('status down'))
      }
      if (url === '/api/gpu-info') {
        return Promise.resolve({ data: {} })
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useEnginesStore()
    await expect(store.fetchSystemStatus()).rejects.toThrow('status down')
    expect(store.loading).toBe(false)
  })

  it('exports fetchGpuInfo for hardware polling', async () => {
    const gpuInfo = { gpus: [{ index: 0, name: 'RTX 4090' }] }
    vi.mocked(axios.get).mockResolvedValue({ data: gpuInfo })
    const store = useEnginesStore()
    expect(store.fetchGpuInfo).toBeTypeOf('function')
    await expect(store.fetchGpuInfo()).resolves.toEqual(gpuInfo)
    expect(store.gpuInfo).toEqual(gpuInfo)
    expect(axios.get).toHaveBeenCalledWith('/api/gpu-info')
  })

  it('fetchRuntimePlan keeps the previous default on failure', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    vi.mocked(axios.get).mockRejectedValue(new Error('pending failed'))

    const store = useEnginesStore()
    const result = await store.fetchRuntimePlan()

    expect(result).toEqual({
      applicable: false,
      pending: false,
      changes: [],
      reason: null,
    })
  })

  it('fetchAll settles every request without throwing', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    vi.mocked(axios.get).mockImplementation((url) => {
      if (url === '/api/engine-versions') {
        return Promise.resolve({ data: [] })
      }
      if (url === '/api/cuda/status') {
        return Promise.reject(new Error('cuda down'))
      }
      if (url === '/api/engines/lmdeploy/status') {
        return Promise.resolve({ data: { installed: false } })
      }
      if (url === '/api/status') {
        return Promise.resolve({ data: { proxy_status: { healthy: true } } })
      }
      if (url === '/api/gpu-info') {
        return Promise.resolve({ data: { cpu_threads: 8 } })
      }
      if (url === '/api/runtime/stale') {
        return Promise.reject(new Error('stale failed'))
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useEnginesStore()
    await expect(store.fetchAll()).resolves.toBeUndefined()
    expect(store.systemStatus).toEqual({ proxy_status: { healthy: true } })
    expect(store.gpuInfo).toEqual({ cpu_threads: 8 })
  })

  it('rides the canonical /api/cuda host routes', async () => {
    vi.mocked(axios.get).mockResolvedValue({ data: { installed: false } })
    vi.mocked(axios.post).mockResolvedValue({ data: { ok: true } })
    const store = useEnginesStore()
    await store.fetchCudaStatus()
    expect(axios.get).toHaveBeenLastCalledWith('/api/cuda/status')
    await store.installCuda({ version: '12.8' })
    expect(axios.post).toHaveBeenLastCalledWith('/api/cuda/install', { version: '12.8' })
    await store.activateCuda({ version: '12.8' })
    expect(axios.post).toHaveBeenLastCalledWith('/api/cuda/activate', { version: '12.8' })
    expect(axios.get).toHaveBeenLastCalledWith('/api/cuda/status')
    await store.uninstallCuda()
    expect(axios.post).toHaveBeenLastCalledWith('/api/cuda/uninstall', {})
    expect(axios.get).toHaveBeenLastCalledWith('/api/cuda/status')
    await store.cleanupCudaInstallers()
    expect(axios.post).toHaveBeenLastCalledWith('/api/cuda/cleanup')
    expect(axios.get).toHaveBeenLastCalledWith('/api/cuda/status')
  })

  it('scans engine params through the engine-scoped generic route', async () => {
    vi.mocked(axios.post).mockResolvedValue({ data: { ok: true } })
    const store = useEnginesStore()
    await store.scanEngineParams('audio_cpp', null, { modelId: 'm1' })
    expect(axios.post).toHaveBeenLastCalledWith('/api/engines/audio_cpp/scan-params', {
      model_id: 'm1',
    })
    await store.scanEngineParams('llama_cpp', 'source-main')
    expect(axios.post).toHaveBeenLastCalledWith('/api/engines/llama_cpp/scan-params', {
      version: 'source-main',
    })
    await store.scanEngineParams('ik_llama')
    expect(axios.post).toHaveBeenLastCalledWith('/api/engines/ik_llama/scan-params', {})
  })

  it('verifies a llama build through the engine-scoped verify route', async () => {
    vi.mocked(axios.get).mockImplementation(async (url) => {
      if (url === '/api/engines/llama_cpp/versions/llama_cpp%3Ab7600/verify') {
        return {
          data: {
            version: 'b7600',
            verification: { 'llama-server': true },
            commands: { 'llama-server': '/opt/llama-server' },
            all_available: false,
          },
        }
      }
      if (url === '/api/engines/llama_cpp/build-capabilities') {
        return {
          data: {
            cuda: { available: true, recommended: true, reason: '1 NVIDIA GPU(s) detected' },
            openblas: { available: false, recommended: false, reason: 'OpenBLAS not installed' },
          },
        }
      }
      throw new Error(`Unexpected GET ${url}`)
    })

    const store = useEnginesStore()
    await expect(store.verifyLlamaVersion('llama_cpp:b7600')).resolves.toMatchObject({
      all_available: false,
    })
    await expect(store.fetchBuildCapabilities('llama_cpp')).resolves.toMatchObject({
      cuda: { available: true },
    })
    expect(axios.get).toHaveBeenCalledWith(
      '/api/engines/llama_cpp/versions/llama_cpp%3Ab7600/verify',
    )
    expect(axios.get).toHaveBeenCalledWith('/api/engines/llama_cpp/build-capabilities')
  })
})
