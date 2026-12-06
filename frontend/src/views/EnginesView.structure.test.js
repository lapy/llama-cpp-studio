import { beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { reactive } from 'vue'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'
import EnginesView from './EnginesView.vue'
import { pinnedEngineIds } from '@/composables/engineCatalog'
import { DEFAULT_AUDIO_ENGINE_ID } from '@/engines/registry'
import { engineStoreAccessors } from '@/test-fixtures/engineStoreAccessors'

const toastAdd = vi.fn()
const fetchAll = vi.fn()

vi.mock('vue-router', () => ({
  useRoute: () => ({ hash: '' }),
}))

vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: vi.fn() }),
}))

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

vi.mock('@/stores/progress', () => ({
  useProgressStore: () => ({ subscribe: () => () => {} }),
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => enginesStore,
}))

const enginesStore = reactive({
  ...engineStoreAccessors(),
  audioCppVersions: [],
  engineDescriptors: [],
  cudaStatus: {},
  systemStatus: {},
  loading: false,
  fetchAll,
  fetchCudaStatus: vi.fn().mockResolvedValue(undefined),
  fetchLlamaVersions: vi.fn().mockResolvedValue(undefined),
  fetchSystemStatus: vi.fn().mockResolvedValue(undefined),
  fetchEngineDescriptors: vi.fn().mockResolvedValue([]),
  fetchServerBackedStatuses: vi.fn().mockResolvedValue(undefined),
})

// Server descriptors for the two generic-panel cards: audio.cpp (audio tasks,
// CPU+CUDA) and a text-generation engine (SM70). Both count and filter through
// the same descriptor-driven catalog as every other engine.
function audioDescriptor(overrides = {}) {
  return {
    // The audio engine id comes from the registry (one identity source).
    id: DEFAULT_AUDIO_ENGINE_ID,
    label: 'audio.cpp',
    ui_kind: 'audio',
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
    repository_source: 'audio.cpp',
    tasks: ['asr', 'tts'],
    artifact_formats: ['mixed', 'safetensors'],
    cpu_supported: true,
    installed_versions: 0,
    active_version: null,
    ...overrides,
  }
}

function revolteDescriptor(overrides = {}) {
  return {
    id: 'revolta',
    label: 'ReVolta',
    ui_kind: 'native',
    install_kind: 'cmake',
    generic_lifecycle: true,
    generic_verbs: ['status', 'install'],
    repository_source: 'ReVolta',
    tasks: ['text-generation'],
    artifact_formats: ['safetensors'],
    gpu_archs: ['sm70'],
    installed_versions: 1,
    active_version: null,
    ...overrides,
  }
}

function mountView() {
  return mount(EnginesView, {
    global: {
      stubs: {
        Button: {
          props: ['label', 'icon', 'text', 'severity', 'loading', 'outlined', 'disabled'],
          emits: ['click'],
          template:
            '<button type="button" :data-label="label" :disabled="disabled" @click="$emit(\'click\')">{{ label }}<slot /></button>',
        },
        Tag: { props: ['value', 'severity'], template: '<span class="tag">{{ value }}</span>' },
        GenericEnginePanel: true,
        ProgressSpinner: true,
      },
    },
  })
}

describe('EnginesView shared page structure', () => {
  beforeEach(() => {
    toastAdd.mockReset()
    fetchAll.mockReset()
    enginesStore.engineDescriptors = []
  })

  it('renders one page header with a count and a single refresh action', async () => {
    fetchAll.mockResolvedValue(undefined)
    const wrapper = mountView()
    await flushPromises()

    const headings = wrapper.findAll('h1')
    expect(headings).toHaveLength(1)
    expect(headings[0].text()).toBe('Engines')
    expect(wrapper.get('.page-header').exists()).toBe(true)
    expect(wrapper.get('.page-header__meta').text()).toContain('0 of')
    const actions = wrapper.findAll('.page-header__actions button')
    expect(actions).toHaveLength(1)
    expect(actions[0].attributes('data-label')).toBe('Refresh')
    wrapper.unmount()
  })

  it('wraps the catalog in a labelled section with an accessible collapse control', async () => {
    fetchAll.mockResolvedValue(undefined)
    const wrapper = mountView()
    await flushPromises()

    const section = wrapper.get('section#runtime-engines')
    const heading = widgetSectionHeading(section)
    expect(heading.text()).toBe('Runtime engines')
    expect(section.attributes('aria-labelledby')).toBe(heading.attributes('id'))

    const toggle = section.findAll('.page-section__actions button')[0]
    expect(toggle.attributes('aria-label')).toBe('Collapse runtime engines')
    expect(toggle.attributes('aria-expanded')).toBe('true')
    expect(toggle.attributes('aria-controls')).toBe('engine-catalog-body')
    expect(wrapper.find('#engine-catalog-body').exists()).toBe(true)

    await toggle.trigger('click')
    expect(toggle.attributes('aria-expanded')).toBe('false')
    expect(toggle.attributes('aria-label')).toBe('Expand runtime engines')
    // The disclosure target stays in the DOM so aria-controls keeps resolving.
    expect(wrapper.get('#engine-catalog-body').element.style.display).toBe('none')
    wrapper.unmount()
  })

  it('shows a loading state until the first catalog load settles', async () => {
    enginesStore.engineDescriptors = [audioDescriptor()]
    let resolveCatalog
    fetchAll.mockReturnValue(
      new Promise((resolve) => {
        resolveCatalog = resolve
      }),
    )
    const wrapper = mountView()
    await flushPromises()

    expect(wrapper.get('.page-loading').text()).toContain('Loading runtime engines')
    expect(wrapper.find('.engine-grid').exists()).toBe(false)

    resolveCatalog(undefined)
    await flushPromises()
    expect(wrapper.find('.page-loading').exists()).toBe(false)
    expect(wrapper.find('.engine-grid').exists()).toBe(true)
    wrapper.unmount()
  })

  it('uses the shared toolbar, summary and reset for filters', async () => {
    fetchAll.mockResolvedValue(undefined)
    const wrapper = mountView()
    await flushPromises()

    const toolbar = wrapper.get('.engine-filters')
    expect(toolbar.classes()).toContain('page-toolbar')
    expect(toolbar.attributes('role')).toBe('group')
    expect(toolbar.attributes('aria-label')).toBe('Engine filters')
    expect(toolbar.get('.page-toolbar__summary').text()).toContain('engines')
    expect(wrapper.get('#engine-task-filter').exists()).toBe(true)
    expect(wrapper.get('#engine-hardware-filter').exists()).toBe(true)
    expect(toolbar.get('.page-toolbar__actions .engine-filters__reset').exists()).toBe(true)
    wrapper.unmount()
  })

  it('has no pinned engine cards left (every engine renders generically)', () => {
    expect(pinnedEngineIds()).toEqual([])
  })

  it('counts server-described engines and renders them through the generic panel', async () => {
    fetchAll.mockResolvedValue(undefined)
    enginesStore.engineDescriptors = [audioDescriptor(), revolteDescriptor()]
    const wrapper = mountView()
    await flushPromises()

    expect(wrapper.get('.page-header__meta').text()).toContain('1 of 2 engines installed')
    // No pinned cards: both engines are the generic panel's server descriptors.
    expect(wrapper.findAll('.engine-card')).toHaveLength(0)
    expect(wrapper.findAll('generic-engine-panel-stub')).toHaveLength(2)
    wrapper.unmount()
  })

  it('filters server-described cards and explains an over-filtered catalog', async () => {
    fetchAll.mockResolvedValue(undefined)
    enginesStore.engineDescriptors = [audioDescriptor(), revolteDescriptor()]
    const wrapper = mountView()
    await flushPromises()

    await wrapper.get('#engine-task-filter').setValue('audio')
    await flushPromises()
    expect(wrapper.findAll('generic-engine-panel-stub')).toHaveLength(1)

    // Audio declares no SM70 support, so the hardware filter empties the page.
    await wrapper.get('#engine-hardware-filter').setValue('sm70')
    await flushPromises()

    const empty = wrapper.get('.page-empty')
    expect(empty.attributes('role')).toBe('status')
    expect(empty.text()).toContain('No engines match these filters')
    expect(empty.text()).toContain('hide every runtime')
    expect(wrapper.find('.engine-grid').exists()).toBe(false)
    expect(wrapper.get('.engine-filters').get('.page-toolbar__summary').text()).toContain('0 of')

    await empty.get('button').trigger('click')
    await flushPromises()
    expect(wrapper.find('.page-empty').exists()).toBe(false)
    expect(wrapper.findAll('generic-engine-panel-stub')).toHaveLength(2)
    wrapper.unmount()
  })
})

function widgetSectionHeading(section) {
  return section.get('.page-section__title')
}

describe('EnginesView shared page primitives', () => {
  // The page used to own the engine card/banner chrome; that now lives in the
  // engine components, and every surface must stay on app theme tokens.
  const SOURCES = {
    view: resolve(dirname(fileURLToPath(import.meta.url)), './EnginesView.vue'),
    card: resolve(dirname(fileURLToPath(import.meta.url)), '../components/engines/EngineCard.vue'),
    updateBanner: resolve(
      dirname(fileURLToPath(import.meta.url)),
      '../components/system/EngineUpdateBanner.vue',
    ),
  }

  function source(key) {
    return readFileSync(SOURCES[key], 'utf8')
  }

  it('uses app theme tokens instead of PrimeVue surface grays', () => {
    for (const key of Object.keys(SOURCES)) {
      const src = source(key)
      expect(src, key).not.toMatch(/var\(--surface-/)
      expect(src, key).not.toMatch(/background: var\(--gray-/)
    }
    expect(source('card')).toContain('background: var(--bg-card)')
    expect(source('updateBanner')).toContain('severity="warning"')
  })

  it('leaves page-level chrome to the shared section primitives', () => {
    const src = source('view')
    expect(src).toContain('<PageSection')
    expect(src).toContain('<LoadingState')
    expect(src).toContain('<EmptyState')
    // Engine dialogs (including verify banners) live in the generic panel.
    expect(src).not.toContain('<StateBanner')
    expect(src).not.toContain('<Dialog')
    // No page-local section lookalike may come back.
    expect(src).not.toContain('ev-section')
  })
})
