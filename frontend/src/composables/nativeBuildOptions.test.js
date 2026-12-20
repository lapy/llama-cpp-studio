/**
 * useNativeBuildOptions: the engine-agnostic native CMake build-options state.
 *
 * A synthetic server-described CMake engine drives the whole surface, proving
 * the composable needs no local registry entry and no engine-id branch. The
 * store is mocked at the module boundary, so the assertions are the exact
 * request shapes the store methods receive.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { nextTick } from 'vue'

const { toastAdd, store } = vi.hoisted(() => ({
  toastAdd: vi.fn(),
  store: {
    engineDescriptors: [],
    cudaStatus: {},
    fetchBuildOptionsForEngine: vi.fn(),
    fetchBuildSettings: vi.fn(),
    saveBuildSettings: vi.fn(),
    saveVersionBuildConfig: vi.fn(),
    fetchBuildCapabilities: vi.fn(),
    verifyLlamaVersion: vi.fn(),
    scanEngineParams: vi.fn(),
    syncVersion: vi.fn(),
    retryVersion: vi.fn(),
    buildSource: vi.fn(),
  },
}))

vi.mock('@/stores/engines', () => ({ useEnginesStore: () => store }))
vi.mock('primevue/usetoast', () => ({ useToast: () => ({ add: toastAdd }) }))

import { useNativeBuildOptions } from './nativeBuildOptions'

const CMAKE_DESCRIPTOR = {
  id: 'cmakecraft',
  label: 'Cmakey',
  repository_source: 'Cmakey Runtime',
  install_kind: 'cmake',
  ui_kind: 'native',
  build_options: true,
}

const CATALOG = {
  categories: [
    {
      id: 'backends',
      label: 'Backends',
      options: [
        { key: 'cuda', type: 'bool', label: 'CUDA', desc: 'CUDA backend', primary: true },
        { key: 'blas', type: 'bool', label: 'BLAS', desc: 'OpenBLAS', primary: true },
      ],
    },
    {
      id: 'artifacts',
      label: 'Artifacts',
      options: [
        { key: 'build_examples', type: 'bool', label: 'Examples', desc: 'Server tools' },
        {
          key: 'cuda_architectures',
          type: 'string',
          label: 'Architectures',
          desc: 'Semicolon list',
        },
      ],
    },
    { id: 'advanced', label: 'Advanced', options: [] },
  ],
  defaults: { cuda: true, build_type: 'Release' },
  build_types: ['Release', 'Debug'],
}

function optionsFor(engineId = CMAKE_DESCRIPTOR.id) {
  return useNativeBuildOptions(engineId)
}

beforeEach(() => {
  toastAdd.mockReset()
  for (const value of Object.values(store)) {
    if (value && typeof value.mockReset === 'function') value.mockReset()
  }
  store.engineDescriptors = [CMAKE_DESCRIPTOR]
  store.cudaStatus = { installed_versions: [{ version: '12.8', is_current: true }] }
  store.fetchBuildOptionsForEngine.mockResolvedValue(CATALOG)
  store.fetchBuildSettings.mockResolvedValue({
    cuda: true,
    build_examples: false,
    tracking_ref: 'master',
    repository_url: 'https://example.test/cmakecraft.git',
  })
  store.saveBuildSettings.mockResolvedValue({})
  store.saveVersionBuildConfig.mockResolvedValue({})
  store.fetchBuildCapabilities.mockResolvedValue({
    cuda: { available: true, recommended: true },
    openblas: { available: false, reason: 'missing libopenblas' },
  })
  store.verifyLlamaVersion.mockResolvedValue({
    all_available: true,
    verification: { 'engine-server': true },
  })
  store.scanEngineParams.mockResolvedValue({ ok: true, param_count: 12 })
})

afterEach(() => {
  vi.useRealTimers()
})

describe('useNativeBuildOptions global settings', () => {
  it('merges the fallback catalog with saved settings and strips settings metadata', async () => {
    const options = optionsFor()
    await options.openGlobal()

    expect(options.visible.value).toBe(true)
    expect(options.frozenVersion.value).toBeNull()
    expect(store.fetchBuildOptionsForEngine).toHaveBeenCalledWith('cmakecraft')
    expect(store.fetchBuildSettings).toHaveBeenCalledWith('cmakecraft')
    expect(options.form.value.commitSha).toBe('master')
    expect(options.form.value.versionSuffix).toBe('')
    expect(options.form.value.buildConfig).toMatchObject({ cuda: true })
    expect(options.form.value.buildConfig.tracking_ref).toBeUndefined()
    expect(options.form.value.buildConfig.repository_url).toBeUndefined()
  })

  it('derives dialog props from the catalog and machine capabilities', async () => {
    const options = optionsFor()
    await options.openGlobal()
    await nextTick()

    const props = options.dialogProps.value
    expect(props.header).toBe('Build settings — Cmakey')
    expect(props.frozen).toBe(false)
    expect(props.optionsLoading).toBe(false)
    expect(props.buildTypePlaceholder).toBe('Release')
    expect(props.showToolkit).toBe(true)
    expect(props.toolkitOptions).toEqual([
      { label: 'Active Studio toolkit', value: '' },
      { label: 'CUDA 12.8 (active)', value: '12.8' },
    ])
    // advanced is always hidden; every other category is rendered.
    expect(props.categories.map((category) => category.id)).toEqual(['backends', 'artifacts'])
    const backends = props.categories[0]
    expect(backends.layout).toBe('grid')
    const cuda = backends.options.find((option) => option.key === 'cuda')
    expect(cuda.disabled).toBe(false)
    expect(props.notices[0].text).toContain('CUDA: available, recommended')
    expect(props.notices[0].text).toContain('OpenBLAS: not available')
    expect(props.fields.map((field) => field.key)).toEqual(['commitSha', 'versionSuffix'])
  })

  it('does not open defaults or save when saved settings cannot be loaded', async () => {
    store.fetchBuildSettings.mockRejectedValueOnce(new Error('offline'))
    const options = optionsFor()
    await options.openGlobal()

    expect(options.visible.value).toBe(false)
    expect(store.saveBuildSettings).not.toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({
        severity: 'error',
        summary: 'Could not load build settings',
      }),
    )
  })

  it('keeps in-progress edits when a manual refresh cannot reload settings', async () => {
    const options = optionsFor()
    await options.openGlobal()
    options.form.value.buildConfig.cuda = false
    store.fetchBuildSettings.mockRejectedValueOnce(new Error('offline'))
    await options.refresh()

    expect(options.form.value.buildConfig.cuda).toBe(false)
    expect(options.notice.value).not.toBeNull()
    expect(store.saveBuildSettings).not.toHaveBeenCalled()
  })

  it('saves global settings with a tracked branch ref', async () => {
    const options = optionsFor()
    await options.openGlobal()
    options.form.value.commitSha = 'main'
    options.form.value.buildConfig.blas = true
    await options.save()

    expect(store.saveBuildSettings).toHaveBeenCalledWith(
      'cmakecraft',
      expect.objectContaining({ blas: true, tracking_ref: 'main' }),
    )
    expect(options.visible.value).toBe(false)
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'Build settings saved' }),
    )
  })

  it('does not track a bare commit ref', async () => {
    const options = optionsFor()
    await options.openGlobal()
    options.form.value.commitSha = 'a'.repeat(40)
    await options.save()

    expect(store.saveBuildSettings).toHaveBeenCalledWith(
      'cmakecraft',
      expect.objectContaining({ tracking_ref: '' }),
    )
  })

  it('keeps edits and exposes a retry notice when persistence is busy', async () => {
    store.saveBuildSettings.mockRejectedValueOnce({
      response: { data: { code: 'STORE_QUEUE_FULL' } },
    })
    const options = optionsFor()
    await options.openGlobal()
    options.form.value.buildConfig.cuda = false
    await options.save()

    expect(options.notice.value.summary).toBe('Save paused')
    expect(options.dialogProps.value.actions.save.disabled).toBe(false)
    expect(options.visible.value).toBe(true)

    store.saveBuildSettings.mockResolvedValueOnce({})
    await options.retry()
    expect(store.saveBuildSettings).toHaveBeenCalledTimes(2)
    expect(options.notice.value).toBeNull()
  })

  it('builds now after persisting the settings and the chosen ref', async () => {
    const options = optionsFor()
    await options.openGlobal()
    options.form.value.versionSuffix = 'nightly'
    await options.buildNow()

    expect(store.saveBuildSettings).toHaveBeenCalledWith(
      'cmakecraft',
      expect.objectContaining({ tracking_ref: 'master' }),
    )
    expect(store.buildSource).toHaveBeenCalledWith({
      commit_sha: 'master',
      repository_source: 'Cmakey Runtime',
      version_suffix: 'nightly',
      build_config: expect.objectContaining({ cuda: true }),
      auto_activate: false,
      source_ref_type: 'branch',
    })
  })

  it('refuses to build without a ref instead of sending an empty commit', async () => {
    store.fetchBuildSettings.mockResolvedValue({})
    const options = optionsFor()
    await options.openGlobal()
    expect(options.form.value.commitSha).toBe('')
    await options.buildNow()

    expect(store.buildSource).not.toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'warn', summary: 'Ref required' }),
    )
  })
})

describe('useNativeBuildOptions frozen versions', () => {
  const VERSION = {
    id: 'cmakecraft:source-main',
    version: 'source-main',
    install_type: 'source',
    source_branch: 'main',
    build_status: 'ready',
    build_config: { enable_cuda: true, enable_blas: false, build_type: 'Debug' },
  }

  it('maps a stored version config into the frozen dialog', async () => {
    const options = optionsFor()
    await options.openVersion(VERSION)
    await nextTick()

    expect(options.frozenVersion.value).toEqual(VERSION)
    expect(options.form.value.commitSha).toBe('')
    expect(options.form.value.buildConfig).toMatchObject({
      cuda: true,
      blas: false,
      build_type: 'Debug',
    })
    const props = options.dialogProps.value
    expect(props.frozen).toBe(true)
    expect(props.frozenVersion).toBe('source-main')
    expect(props.header).toBe('CMake settings — Cmakey · source-main')
    expect(props.actions.save.label).toBe('Save')
    expect(props.actions.rebuild.label).toBe('Save & rebuild')
  })

  it('saves only the frozen version config', async () => {
    const options = optionsFor()
    await options.openVersion(VERSION)
    await options.save()

    expect(store.saveVersionBuildConfig).toHaveBeenCalledWith(
      'cmakecraft:source-main',
      expect.objectContaining({ build_type: 'Debug' }),
    )
    expect(store.saveBuildSettings).not.toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'Build config saved' }),
    )
  })

  it('save and rebuild syncs a branch install', async () => {
    const options = optionsFor()
    await options.openVersion(VERSION)
    await options.saveAndRebuild()

    expect(store.saveVersionBuildConfig).toHaveBeenCalledTimes(1)
    expect(store.syncVersion).toHaveBeenCalledWith('cmakecraft:source-main')
    expect(store.retryVersion).not.toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(expect.objectContaining({ summary: 'Sync started' }))
  })

  it('save and retry rebuilds a failed version in place', async () => {
    const failed = { ...VERSION, build_status: 'failed', retryable: true }
    const options = optionsFor()
    await options.openVersion(failed)
    expect(options.dialogProps.value.actions.rebuild.label).toBe('Save & retry')
    await options.saveAndRebuild()

    expect(store.retryVersion).toHaveBeenCalledWith('cmakecraft:source-main')
    expect(store.syncVersion).not.toHaveBeenCalled()
  })

  it('flags a frozen config reload instead of replacing edits', async () => {
    const options = optionsFor()
    await options.openVersion(VERSION)
    await options.refresh()

    expect(options.notice.value.outcome).toBe('unknown')
    expect(options.notice.value.refresh).toBe(true)
    expect(store.fetchBuildSettings).not.toHaveBeenCalled()
  })
})

describe('useNativeBuildOptions verify, scan and source install', () => {
  it('loads verification results and reports a failed probe', async () => {
    const options = optionsFor()
    await options.verify('cmakecraft:source-main')

    expect(store.verifyLlamaVersion).toHaveBeenCalledWith('cmakecraft:source-main')
    expect(options.verifyVisible.value).toBe(true)
    expect(options.verifyResult.value.all_available).toBe(true)
    expect(options.verifyError.value).toBe('')

    store.verifyLlamaVersion.mockRejectedValueOnce({
      response: { data: { detail: 'binary probe failed' } },
    })
    await options.verify('cmakecraft:source-main')
    expect(options.verifyError.value).toBe('binary probe failed')
    expect(options.verifyLoading.value).toBe(false)
  })

  it('scans CLI parameters and surfaces failures', async () => {
    const options = optionsFor()
    await options.scanParams()
    expect(store.scanEngineParams).toHaveBeenCalledWith('cmakecraft')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'CLI parameters scanned' }),
    )

    store.scanEngineParams.mockResolvedValueOnce({ ok: false, scan_error: 'no binary' })
    await options.scanParams()
    expect(toastAdd).toHaveBeenLastCalledWith(
      expect.objectContaining({ summary: 'Scan failed', detail: 'no binary' }),
    )
  })

  it('provides the merged config and saved refs for a source install', async () => {
    const options = optionsFor()
    const [defaults, config] = await Promise.all([
      options.sourceDefaults(),
      options.configForBuild(),
    ])

    expect(defaults).toEqual({
      repoUrl: 'https://example.test/cmakecraft.git',
      ref: 'master',
    })
    expect(config).toMatchObject({ cuda: true })
    expect(config.tracking_ref).toBeUndefined()
    expect(config.repository_url).toBeUndefined()
  })

  it('resets every dialog surface', async () => {
    const options = optionsFor()
    await options.openVersion({ id: 'cmakecraft:1', version: '1' })
    await options.verify('cmakecraft:1')
    options.reset()

    expect(options.visible.value).toBe(false)
    expect(options.frozenVersion.value).toBeNull()
    expect(options.verifyVisible.value).toBe(false)
    expect(options.verifyResult.value).toBeNull()
  })
})
