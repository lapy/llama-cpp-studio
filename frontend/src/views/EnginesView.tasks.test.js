import { describe, it, expect, beforeEach, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { reactive } from 'vue'
import EnginesView from './EnginesView.vue'
import { engineStoreAccessors } from '@/test-fixtures/engineStoreAccessors'

const toastAdd = vi.fn()
const fetchAll = vi.fn()
const fetchCudaStatus = vi.fn()
const venvFetchStatus = vi.fn()
const fetchLlamaVersions = vi.fn()
const fetchSystemStatus = vi.fn()

const taskUpdatedCallbacks = []

vi.mock('vue-router', () => ({
  useRoute: () => ({ hash: '' }),
}))

vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: vi.fn() }),
}))

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => enginesStore,
}))

vi.mock('@/stores/progress', () => ({
  useProgressStore: () => ({
    subscribe: (eventType, cb) => {
      if (eventType === 'task_updated') taskUpdatedCallbacks.push(cb)
      return () => {}
    },
  }),
}))

function defaultEngineDescriptors() {
  return [
    {
      // audio.cpp is a cmake generic lifecycle: it serves status, versions and
      // build options through the generic panel, with no verify version action.
      id: 'audio_cpp',
      label: 'audio.cpp',
      enabled: true,
      install_kind: 'cmake',
      build_options: true,
      generic_lifecycle: true,
      generic_verbs: [
        'check-updates',
        'status',
        'build-settings',
        'build-options',
        'install',
        'install-source',
        'cancel',
      ],
      version_actions: ['activate', 'delete', 'sync', 'retry', 'build-config'],
      maturity_surfaces: {
        speech_asr: 'stable',
        generic_tasks: 'stable',
        heuristic_discovery: 'experimental',
      },
    },
    {
      // Release-only native engine migrated to the generic panel: three generic
      // verbs, no status/build-settings/remove/install-source.
      id: 'unsloth_llama',
      label: 'Unsloth llama.cpp',
      generic_lifecycle: true,
      generic_verbs: ['check-updates', 'install', 'cancel'],
    },
  ]
}

const enginesStore = reactive({
  ...engineStoreAccessors(),
  llamaVersions: [],
  engineDescriptors: defaultEngineDescriptors(),
  cudaStatus: {},
  systemStatus: {},
  fetchAll,
  fetchCudaStatus,
  venvFetchStatus,
  fetchLlamaVersions,
  fetchSystemStatus,
  fetchEngineDescriptors: vi.fn().mockResolvedValue([]),
})

function mountEnginesView() {
  return mount(EnginesView, {
    global: {
      stubs: {
        Button: {
          props: ['label', 'icon', 'text', 'severity', 'loading', 'outlined', 'disabled'],
          emits: ['click'],
          template:
            '<button :data-label="label" :disabled="disabled" @click="$emit(`click`)">{{ label }}<slot /></button>',
        },
        Tag: { template: '<span><slot /></span>' },
        GenericEnginePanel: true,
        ProgressSpinner: true,
      },
    },
  })
}

describe('EnginesView task integration', () => {
  beforeEach(() => {
    toastAdd.mockReset()
    fetchAll.mockReset()
    fetchCudaStatus.mockReset()
    venvFetchStatus.mockReset()
    fetchLlamaVersions.mockReset()
    fetchSystemStatus.mockReset()
    taskUpdatedCallbacks.length = 0

    fetchAll.mockResolvedValue(undefined)
    fetchCudaStatus.mockResolvedValue(undefined)
    venvFetchStatus.mockResolvedValue(undefined)
    fetchLlamaVersions.mockResolvedValue(undefined)
    fetchSystemStatus.mockResolvedValue(undefined)
    enginesStore.engineDescriptors = defaultEngineDescriptors()
  })

  it('refreshes CUDA status when cuda install task completes', async () => {
    mountEnginesView()
    await flushPromises()

    expect(taskUpdatedCallbacks).toHaveLength(1)
    await taskUpdatedCallbacks[0]({
      task_id: 'install_cuda_install_1',
      type: 'install',
      status: 'completed',
      metadata: { manager: 'cuda' },
    })
    await flushPromises()

    expect(fetchCudaStatus).toHaveBeenCalledTimes(1)
  })

  it('refreshes migrated engines through venvFetchStatus + fetchLlamaVersions when their task completes', async () => {
    mountEnginesView()
    await flushPromises()
    const callback = taskUpdatedCallbacks[0]

    // These engines render through the generic panel, so task completion runs
    // the generic status helper plus the shared version list — no per-engine
    // status API and no legacy dialog state.
    const MIGRATED = [
      ['lmdeploy', 'lmdeploy'],
      ['1cat_vllm', 'onecat_vllm'],
      ['sglang', 'sglang'],
      ['sglang_v100', 'sglang_v100'],
      ['sglang_sxm2', 'sglang_sxm2'],
      ['vllm', 'vllm'],
    ]
    for (const [engineId, manager] of MIGRATED) {
      venvFetchStatus.mockClear()
      fetchLlamaVersions.mockClear()
      await callback({
        task_id: `install_${engineId}_1`,
        type: 'install',
        status: 'completed',
        metadata: { manager },
      })
      await flushPromises()

      expect(venvFetchStatus, manager).toHaveBeenCalledWith(engineId)
      expect(fetchLlamaVersions, manager).toHaveBeenCalledTimes(1)
    }
  })

  it('refreshes a release-only engine without probing an unserved status verb', async () => {
    mountEnginesView()
    await flushPromises()
    const callback = taskUpdatedCallbacks[0]

    // Unsloth llama.cpp is a release-only native engine rendered by the generic
    // panel (three verbs; no per-engine status endpoint). Task completion
    // refreshes the shared version list and must NOT probe status.
    await callback({
      task_id: 'install_unsloth_llama_1',
      type: 'install',
      status: 'completed',
      metadata: { manager: 'unsloth_llama' },
    })
    await flushPromises()

    expect(venvFetchStatus).not.toHaveBeenCalled()
    expect(fetchLlamaVersions).toHaveBeenCalledTimes(1)
    expect(toastAdd).not.toHaveBeenCalled()
  })

  it('refreshes audio.cpp through the generic path (status + versions)', async () => {
    mountEnginesView()
    await flushPromises()

    // audio.cpp build tasks report `metadata.engine`; the generic panel path
    // serves status, so completion refreshes both the keyed status and the
    // shared version list (and the page's build summary).
    await taskUpdatedCallbacks[0]({
      task_id: 'build_audio_cpp_source-release-0.2_1',
      type: 'build',
      status: 'completed',
      metadata: { engine: 'audio_cpp' },
    })
    await flushPromises()

    expect(venvFetchStatus).toHaveBeenCalledWith('audio_cpp')
    expect(fetchLlamaVersions).toHaveBeenCalledTimes(1)
    expect(fetchSystemStatus).toHaveBeenCalledTimes(1)
  })

  it('shows error toast when lmdeploy install task fails', async () => {
    mountEnginesView()
    await flushPromises()

    await taskUpdatedCallbacks[0]({
      task_id: 'install_lmdeploy_install_1',
      type: 'install',
      status: 'failed',
      message: 'pip failed',
      metadata: { manager: 'lmdeploy' },
    })
    await flushPromises()

    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({
        severity: 'error',
        summary: 'LMDeploy install failed',
        detail: 'pip failed',
      }),
    )
  })

  it('refreshes engine versions when build task completes', async () => {
    mountEnginesView()
    await flushPromises()

    await taskUpdatedCallbacks[0]({
      task_id: 'build_source-main_1',
      type: 'build',
      status: 'completed',
    })
    await flushPromises()

    expect(fetchLlamaVersions).toHaveBeenCalledTimes(1)
    expect(fetchSystemStatus).toHaveBeenCalledTimes(1)
  })

  it('task-completion handling carries byte-exact labels, fallbacks and timings per family', async () => {
    mountEnginesView()
    await flushPromises()
    const cb = taskUpdatedCallbacks[0]

    // Migrated engines share the generic venv fallback: engine label +
    // "operation failed" and the generic status/version refresh.
    await cb({
      task_id: 'install_lmdeploy_1',
      type: 'install',
      status: 'failed',
      metadata: { manager: 'lmdeploy' },
    })
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({
        summary: 'LMDeploy install failed',
        detail: 'LMDeploy operation failed',
        life: 5000,
      }),
    )
    expect(venvFetchStatus).toHaveBeenCalledWith('lmdeploy')
  })

  it('refreshes native CMake builds through the generic panel path', async () => {
    enginesStore.engineDescriptors = [
      ...enginesStore.engineDescriptors,
      {
        id: 'llama_cpp',
        label: 'llama.cpp',
        install_kind: 'cmake',
        generic_lifecycle: true,
        generic_verbs: ['check-updates', 'build-settings', 'install', 'install-source', 'cancel'],
      },
    ]
    mountEnginesView()
    await flushPromises()
    const cb = taskUpdatedCallbacks[0]

    await cb({
      task_id: 'build_source-main_1',
      type: 'build',
      status: 'completed',
      metadata: { engine: 'llama_cpp' },
    })
    await flushPromises()

    // Generic path: version rows + system summary, and NO status probe (the
    // native lifecycle serves no per-engine status verb).
    expect(fetchLlamaVersions).toHaveBeenCalledTimes(1)
    expect(fetchSystemStatus).toHaveBeenCalledTimes(1)
    expect(venvFetchStatus).not.toHaveBeenCalled()
  })

  it('renders audio.cpp through the generic panel with no legacy dialog', async () => {
    const wrapper = mountEnginesView()
    await flushPromises()

    // Both server-described engines render generically; the pinned audio
    // dialog and its harness are gone from the view.
    expect(wrapper.findAll('generic-engine-panel-stub')).toHaveLength(2)
    expect(wrapper.find('.engine-modal-body').exists()).toBe(false)
    expect(wrapper.find('.dialog-stub').exists()).toBe(false)
    wrapper.unmount()
  })

  it('renders the compact engine filter toolbar and resets both selects', async () => {
    const wrapper = mountEnginesView()
    await flushPromises()

    expect(wrapper.get('.engine-filters').classes()).toContain('compact-toolbar')
    expect(wrapper.get('.engine-filters').findAll('.compact-field')).toHaveLength(2)
    await wrapper.get('#engine-task-filter').setValue('audio')
    await wrapper.get('#engine-hardware-filter').setValue('cpu')
    expect(wrapper.get('#engine-task-filter').element.value).toBe('audio')
    expect(wrapper.get('#engine-hardware-filter').element.value).toBe('cpu')

    await wrapper.get('.engine-filters__reset').trigger('click')
    expect(wrapper.get('#engine-task-filter').element.value).toBe('all')
    expect(wrapper.get('#engine-hardware-filter').element.value).toBe('all')
    wrapper.unmount()
  })
})
