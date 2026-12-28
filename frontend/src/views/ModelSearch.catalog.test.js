import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'
import { reactive, ref } from 'vue'
import ModelSearch from './ModelSearch.vue'
import { useProgressStore } from '@/stores/progress'

let activeWrapper = null
let settlePendingDownload = null
let settlePendingSearch = null

const downloadGgufBundle = vi.fn()
const downloadSafetensorsBundle = vi.fn()
const installCatalogModel = vi.fn()
const updateModelProjector = vi.fn()
const updateModelMtp = vi.fn()
const updateModelDflash = vi.fn()
const searchCatalog = vi.fn()
const toastAdd = vi.fn()
const fetchModels = vi.fn()
const fetchSafetensorsModels = vi.fn()
const fetchHuggingfaceTokenStatus = vi.fn()
const routerPush = vi.fn()
const routerReplace = vi.fn().mockResolvedValue(undefined)
const routeQuery = ref({})

vi.mock('axios', () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
  },
}))

vi.mock('vue-router', () => ({
  useRouter: () => ({ push: routerPush, replace: routerReplace }),
  RouterLink: {
    name: 'RouterLink',
    props: ['to'],
    template: '<a :href="to"><slot /></a>',
  },
  useRoute: () => ({
    name: 'search',
    get query() {
      return routeQuery.value
    },
  }),
}))

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: (...args) => toastAdd(...args) }),
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => ({
    engineDescriptors: [],
    fetchEngineDescriptors: vi.fn().mockResolvedValue(undefined),
  }),
}))

vi.mock('@/stores/models', () => ({
  useModelStore: () => modelStore,
}))

const modelStore = reactive({
  models: [],
  safetensorsModels: [],
  hasHuggingfaceToken: true,
  searchQuery: ref(''),
  searchLastQuery: ref(''),
  searchHasSearched: ref(true),
  searchResults: ref([]),
  searchLoading: ref(false),
  searchFormat: ref('gguf'),
  catalogFacets: ref({}),
  catalogProviderStatus: ref({}),
  catalogTotal: ref(0),
  catalogPage: ref(1),
  catalogHasMore: ref(false),
  allQuantizations: [],
  downloadGgufBundle,
  downloadSafetensorsBundle,
  installCatalogModel,
  updateModelProjector,
  updateModelMtp,
  updateModelDflash,
  searchCatalog,
  fetchModels,
  fetchSafetensorsModels,
  fetchHuggingfaceTokenStatus,
  clearSearchState: vi.fn(),
})

function catalogAudioResult({
  method = 'direct',
  gated = false,
  family = 'qwen3_asr',
  tasks = ['asr'],
  external_inputs_required = false,
  external_inputs_optional = false,
} = {}) {
  return {
    id: 'audio_cpp:Qwen3-ASR-0.6B',
    provider: 'audio_cpp',
    provider_item_id: 'Qwen3-ASR-0.6B',
    display_name: 'Qwen3 ASR 0.6B',
    artifact_format: 'mixed',
    family,
    tasks,
    gated,
    compatible_engines: gated ? [] : ['audio_cpp'],
    input_modalities: ['audio'],
    output_modalities: ['text'],
    source: { kind: 'huggingface_snapshot', repo_id: 'Qwen/Qwen3-ASR-0.6B' },
    install_variants: [
      {
        id: 'Qwen3-ASR-0.6B',
        label: 'Qwen3 ASR 0.6B',
        method,
        method_label:
          method === 'direct' ? 'Direct HF' : method === 'composite' ? 'Assemble' : 'Convert',
        method_hint:
          method === 'direct'
            ? 'Downloads a ready Hugging Face snapshot into the framework layout (prefers audio.cpp model_manager_v2 when available).'
            : 'Installs with model_manager_v2.py.',
        installable: true,
        uses_model_manager: method !== 'direct',
        manager_backend: 'v2',
        external_inputs_required,
        external_inputs_optional,
      },
    ],
  }
}

function catalogHfResult({
  withProjector = false,
  withMtp = false,
  withDflash = false,
  variantCount = 1,
  gated = false,
  downloads = 1200,
  likes = 45,
  author = 'org',
} = {}) {
  const quantizations = {}
  const install_variants = []
  for (let i = 0; i < variantCount; i += 1) {
    const id = i === 0 ? 'Q4_K_M' : `Q${i}_K`
    quantizations[id] = {
      quantization: id,
      files: [{ filename: `model-${id}.gguf`, size: 100 + i }],
    }
    install_variants.push({
      id,
      label: id,
      method: 'direct',
      installable: true,
      files: [`model-${id}.gguf`],
      size_bytes: 100 + i,
    })
  }
  return {
    id: 'huggingface:org/model:gguf',
    provider: 'huggingface',
    provider_item_id: 'org/model:gguf',
    display_name: 'org/model',
    artifact_format: 'gguf',
    source: { id: 'org/model' },
    tasks: ['text-generation'],
    features: [
      ...(withProjector ? ['multimodal'] : []),
      ...(withMtp ? ['mtp'] : []),
      ...(withDflash ? ['dflash'] : []),
    ],
    gated,
    compatible_engines: ['llama_cpp', 'ik_llama'],
    metadata: {
      pipeline_tag: 'text-generation',
      downloads,
      likes,
      raw: {
        author,
        downloads,
        likes,
        quantizations,
        mmproj_files: withProjector
          ? [
              { filename: 'mmproj-F16.gguf', size: 50 },
              { filename: 'mmproj-F32.gguf', size: 90 },
            ]
          : [],
        mtp_files: withMtp
          ? [
              { filename: 'MTP/mtp-model-Q4_0.gguf', size: 40, label: 'Q4_0' },
              { filename: 'MTP/mtp-model-Q8_0.gguf', size: 80, label: 'Q8_0' },
            ]
          : [],
        dflash_files: withDflash
          ? [{ filename: 'laguna-s-2.1-DFlash-BF16.gguf', size: 2200, label: 'BF16' }]
          : [],
      },
    },
    install_variants,
  }
}

function mountCatalogSearch() {
  activeWrapper = mount(ModelSearch, {
    global: {
      directives: {
        tooltip: () => {},
      },
      stubs: {
        Button: {
          props: ['label', 'loading', 'disabled'],
          template:
            '<button :data-label="label" :data-loading="loading ? \'1\' : \'0\'" :disabled="disabled">{{ label }}</button>',
        },
        RouterLink: {
          props: ['to'],
          template: '<a :href="to"><slot /></a>',
        },
        Tag: {
          props: ['value'],
          template: '<span class="tag">{{ value }}</span>',
        },
        InputText: {
          props: ['modelValue', 'placeholder', 'class'],
          emits: ['update:modelValue'],
          template: `<input
            class="input-stub"
            :class="$attrs.class"
            :value="modelValue"
            :placeholder="placeholder"
            @input="$emit('update:modelValue', $event.target.value)"
          >`,
        },
        Select: {
          props: [
            'modelValue',
            'options',
            'optionLabel',
            'optionValue',
            'disabled',
            'id',
            'inputId',
          ],
          template: `<select
            class="dropdown-stub"
            :id="inputId || id"
            :value="modelValue"
            :disabled="disabled"
            :data-option-count="(options || []).length"
            @change="$emit('update:modelValue', $event.target.value)"
          >
            <option
              v-for="opt in options || []"
              :key="String(opt[optionValue || 'value'])"
              :value="opt[optionValue || 'value']"
            >{{ opt[optionLabel || 'label'] }}</option>
          </select>`,
        },
        LoadingState: true,
        EmptyState: {
          props: ['title', 'description', 'role'],
          template:
            '<div class="empty-stub" :role="role"><h2>{{ title }}</h2><p v-if="description">{{ description }}</p><slot /></div>',
        },
        Dialog: {
          props: ['visible', 'header', 'modal', 'style', 'class'],
          emits: ['update:visible'],
          template: `
            <div v-if="visible" class="dialog-stub" :data-header="header">
              <slot />
              <div class="dialog-footer"><slot name="footer" /></div>
            </div>
          `,
        },
      },
    },
  })
  return activeWrapper
}

describe('ModelSearch catalog integration', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    routeQuery.value = {}
    routerPush.mockReset()
    routerReplace.mockReset()
    routerReplace.mockResolvedValue(undefined)
    downloadGgufBundle.mockReset()
    downloadSafetensorsBundle.mockReset()
    installCatalogModel.mockReset()
    updateModelProjector.mockReset()
    updateModelMtp.mockReset()
    updateModelDflash.mockReset()
    searchCatalog.mockReset()
    modelStore.clearSearchState.mockReset()
    toastAdd.mockReset()
    fetchModels.mockReset()
    fetchSafetensorsModels.mockReset()
    fetchHuggingfaceTokenStatus.mockResolvedValue(undefined)
    downloadGgufBundle.mockResolvedValue({})
    updateModelProjector.mockResolvedValue({ applied: true, message: 'Projector applied' })
    updateModelMtp.mockResolvedValue({ applied: true, message: 'MTP draft applied' })
    updateModelDflash.mockResolvedValue({ applied: true, message: 'DFlash draft applied' })
    fetchModels.mockResolvedValue(undefined)
    fetchSafetensorsModels.mockResolvedValue(undefined)
    modelStore.hasHuggingfaceToken = true
    modelStore.allQuantizations = []
    searchCatalog.mockImplementation(async () => {
      const data = {
        items: [catalogHfResult()],
        total: 1,
        page: 1,
        has_more: false,
        provider_status: {},
      }
      modelStore.searchResults = data.items
      modelStore.catalogTotal = data.total
      modelStore.searchHasSearched = true
      modelStore.searchLastQuery = 'org'
      return data
    })

    modelStore.searchFormat = 'gguf'
    modelStore.searchQuery = 'org'
    modelStore.searchResults = []
    modelStore.catalogTotal = 0
    modelStore.searchHasSearched = false
    modelStore.searchLastQuery = ''
  })

  afterEach(async () => {
    vi.useRealTimers()
    activeWrapper?.unmount()
    activeWrapper = null
    settlePendingDownload?.({})
    settlePendingDownload = null
    settlePendingSearch?.({
      items: [],
      total: 0,
      page: 1,
      has_more: false,
      provider_status: {},
    })
    settlePendingSearch = null
    await flushPromises()
  })

  async function mountAndSearch(resultFactory = catalogHfResult) {
    searchCatalog.mockImplementation(async () => {
      const data = {
        items: [resultFactory()],
        total: 1,
        page: 1,
        has_more: false,
        provider_status: {},
      }
      modelStore.searchResults = data.items
      modelStore.catalogTotal = data.total
      modelStore.searchHasSearched = true
      modelStore.searchLastQuery = 'org'
      return data
    })

    const wrapper = mountCatalogSearch()
    await flushPromises()
    const searchBtn = wrapper
      .findAll('button')
      .find((btn) => btn.attributes('data-label') === 'Search')
    expect(searchBtn).toBeTruthy()
    await searchBtn.trigger('click')
    await flushPromises()
    return wrapper
  }

  it('queries the catalog only after Search or Enter', async () => {
    const wrapper = mountCatalogSearch()
    await flushPromises()
    searchCatalog.mockClear()

    const input = wrapper.get('.input-stub')
    await input.setValue('qwen')
    await input.setValue('qwen2')
    await flushPromises()
    expect(searchCatalog).not.toHaveBeenCalled()

    await input.trigger('keyup.enter')
    await flushPromises()
    expect(searchCatalog).toHaveBeenCalledTimes(1)
  })

  it('restores a route-query search even when library warm-up fails', async () => {
    routeQuery.value = { q: 'qwen' }
    fetchModels.mockRejectedValueOnce(new Error('library offline'))
    fetchSafetensorsModels.mockRejectedValueOnce(new Error('library offline'))
    const wrapper = mountCatalogSearch()
    await flushPromises()

    expect(searchCatalog).toHaveBeenCalledTimes(1)
    expect(searchCatalog.mock.calls[0][0]).toBe('qwen')
    expect(wrapper.text()).toContain('1 result')
  })

  it('synchronizes the initial route after a successful current search', async () => {
    routeQuery.value = { q: 'org', format: 'all' }
    routerReplace.mockImplementation(async ({ query }) => {
      routeQuery.value = query
    })
    const wrapper = mountCatalogSearch()
    await flushPromises()

    expect(searchCatalog).toHaveBeenCalledWith('org', expect.objectContaining({ page: 1 }))
    expect(routerReplace).toHaveBeenCalledWith({ name: 'search', query: { q: 'org' } })
    expect(
      wrapper.findAll('[role="status"]').some((node) => node.text().includes('Page 1 of 1')),
    ).toBe(true)
  })

  it('does not synchronize the initial route after a failed search', async () => {
    routeQuery.value = { q: 'org', format: 'all' }
    searchCatalog.mockRejectedValue(new Error('Catalog offline'))
    const wrapper = mountCatalogSearch()
    await flushPromises()

    expect(searchCatalog).toHaveBeenCalledWith('org', expect.objectContaining({ page: 1 }))
    expect(routerReplace).not.toHaveBeenCalled()
    expect(wrapper.get('.empty-stub').text()).toContain('Catalog offline')
  })

  it('invalidates an initial pending search when the route becomes empty', async () => {
    routeQuery.value = { q: 'org', format: 'all' }
    let resolveInitialSearch
    let invalidated = false
    searchCatalog.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveInitialSearch = () => {
            if (invalidated) {
              resolve(null)
              return
            }
            const data = {
              items: [catalogHfResult()],
              total: 1,
              page: 1,
              has_more: false,
              provider_status: {},
            }
            modelStore.searchResults = data.items
            modelStore.catalogTotal = data.total
            modelStore.searchHasSearched = true
            modelStore.searchLastQuery = 'org'
            resolve(data)
          }
        }),
    )
    modelStore.clearSearchState.mockImplementation(() => {
      invalidated = true
      modelStore.searchQuery = ''
      modelStore.searchLastQuery = ''
      modelStore.searchHasSearched = false
      modelStore.searchResults = []
      modelStore.catalogTotal = 0
    })

    const wrapper = mountCatalogSearch()
    await flushPromises()
    expect(searchCatalog).toHaveBeenCalledTimes(1)
    expect(resolveInitialSearch).toBeTypeOf('function')

    routeQuery.value = {}
    await flushPromises()
    expect(modelStore.clearSearchState).toHaveBeenCalledTimes(1)

    resolveInitialSearch()
    await flushPromises()

    expect(routerReplace).not.toHaveBeenCalled()
    expect(wrapper.get('.input-stub').element.value).toBe('')
    expect(wrapper.findAll('[role="status"]').some((node) => node.text().includes('loaded'))).toBe(
      false,
    )
  })

  it('handles rejected route replacement without stale state or unhandled rejections', async () => {
    const unhandledRejections = []
    const onUnhandledRejection = (reason) => unhandledRejections.push(reason)
    process.on('unhandledRejection', onUnhandledRejection)
    let wrapper
    let rejectInitialNavigation
    routeQuery.value = { q: 'org', format: 'all' }
    searchCatalog.mockImplementation(async (query) => {
      const data = {
        items: [{ ...catalogHfResult(), id: query, display_name: `${query}/model` }],
        total: 1,
        page: 1,
        has_more: false,
        provider_status: {},
      }
      modelStore.searchResults = data.items
      modelStore.catalogTotal = data.total
      modelStore.searchHasSearched = true
      modelStore.searchLastQuery = query
      return data
    })
    routerReplace.mockImplementation(
      () =>
        new Promise((_resolve, reject) => {
          rejectInitialNavigation = reject
        }),
    )

    try {
      wrapper = mountCatalogSearch()
      await flushPromises()
      expect(routerReplace).toHaveBeenCalled()
      expect(rejectInitialNavigation).toBeTypeOf('function')

      routeQuery.value = { q: 'new' }
      await flushPromises()
      expect(wrapper.get('.input-stub').element.value).toBe('new')
      expect(wrapper.get('.catalog-card__title').text()).toBe('new/model')
      expect(modelStore.searchLastQuery).toBe('new')

      rejectInitialNavigation(new Error('initial navigation rejected'))
      await flushPromises()

      expect(unhandledRejections).toEqual([])
      expect(wrapper.get('.input-stub').element.value).toBe('new')
      expect(wrapper.get('.catalog-card__title').text()).toBe('new/model')
      expect(modelStore.searchLastQuery).toBe('new')

      routerReplace.mockRejectedValue(new Error('clear navigation rejected'))
      await wrapper.get('.clear-btn').trigger('click')
      await flushPromises()

      expect(routerReplace).toHaveBeenCalledWith({ name: 'search', query: {} })
      expect(wrapper.get('.input-stub').element.value).toBe('')
      expect(unhandledRejections).toEqual([])
    } finally {
      process.off('unhandledRejection', onUnhandledRejection)
      wrapper?.unmount()
    }
  })

  it('downloads Hugging Face catalog variants instead of calling install', async () => {
    const wrapper = await mountAndSearch()

    const downloadBtn = wrapper.find('button[data-label="Download"]')
    expect(downloadBtn.exists()).toBe(true)

    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadGgufBundle).toHaveBeenCalledWith(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      null,
      0,
      null,
      0,
      null,
      0,
      null,
      0,
    )
    expect(installCatalogModel).not.toHaveBeenCalled()
  })

  it('does not report Download failed when only the follow-up library refresh fails', async () => {
    const wrapper = await mountAndSearch()
    fetchModels.mockRejectedValueOnce(new Error('library offline'))

    await wrapper.find('button[data-label="Download"]').trigger('click')
    await flushPromises()

    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', summary: 'Download started' }),
    )
    expect(toastAdd).not.toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'Download failed' }),
    )
  })

  it('associates the sort label and does not repeat a repository id as subtitle', async () => {
    const wrapper = await mountAndSearch()

    expect(wrapper.get('label[for="catalog-search-sort"]').text()).toBe('Sort')
    expect(wrapper.get('#catalog-search-sort').element.tagName).toBe('SELECT')
    expect(wrapper.get('.catalog-card__title').text()).toBe('org/model')
    expect(wrapper.find('.catalog-card__id').exists()).toBe(false)
  })

  it('announces the loaded result count for assistive technology', async () => {
    const wrapper = await mountAndSearch()
    expect(
      wrapper.findAll('[role="status"]').some((node) => node.text().includes('1 result loaded')),
    ).toBe(true)
  })

  it('clears local query, error, and announcement state', async () => {
    const wrapper = await mountAndSearch()
    modelStore.searchQuery = 'org'
    modelStore.clearSearchState.mockImplementation(() => {
      modelStore.searchQuery = ''
      modelStore.searchLastQuery = ''
      modelStore.searchHasSearched = false
      modelStore.searchResults = []
      modelStore.catalogTotal = 0
      modelStore.catalogPage = 1
      modelStore.catalogHasMore = false
    })
    await flushPromises()

    searchCatalog.mockRejectedValueOnce(new Error('Catalog offline'))
    await wrapper.find('button[data-label="Search"]').trigger('click')
    await flushPromises()
    expect(wrapper.get('.state-banner--warning').text()).toContain('Could not refresh search')
    expect(wrapper.find('.clear-btn').exists()).toBe(true)

    await wrapper.get('.clear-btn').trigger('click')
    await flushPromises()

    expect(modelStore.clearSearchState).toHaveBeenCalled()
    expect(routerReplace).toHaveBeenCalledWith({ name: 'search', query: {} })
    expect(wrapper.get('.input-stub').element.value).toBe('')
    expect(wrapper.find('.state-banner--warning').exists()).toBe(false)
    expect(wrapper.find('[role="alert"]').exists()).toBe(false)
    expect(
      wrapper.findAll('[role="status"]').some((node) => node.text().includes('result loaded')),
    ).toBe(false)
  })

  it('does not announce or focus a failed catalog refresh', async () => {
    const wrapper = await mountAndSearch()
    modelStore.searchQuery = 'org'
    modelStore.catalogHasMore = true
    modelStore.catalogTotal = 40
    await flushPromises()
    const resultsRegion = wrapper.get('.catalog-results')
    const focus = vi.fn()
    resultsRegion.element.focus = focus

    searchCatalog.mockRejectedValueOnce(new Error('Catalog offline'))
    await wrapper.find('button[data-label="Next"]').trigger('click')
    await flushPromises()

    expect(wrapper.get('.state-banner--warning').text()).toContain('Could not refresh search')
    expect(searchCatalog).toHaveBeenLastCalledWith('org', expect.objectContaining({ page: 2 }))
    expect(
      wrapper.findAll('[role="status"]').some((node) => node.text().includes('result loaded')),
    ).toBe(false)
    expect(focus).not.toHaveBeenCalled()
  })

  it('does not announce or focus an empty catalog page', async () => {
    const wrapper = await mountAndSearch()
    modelStore.catalogHasMore = true
    modelStore.catalogTotal = 40
    await flushPromises()
    const resultsRegion = wrapper.get('.catalog-results')
    const focus = vi.fn()
    resultsRegion.element.focus = focus

    searchCatalog.mockImplementation(async () => {
      const data = { items: [], total: 0, page: 2, has_more: false, provider_status: {} }
      modelStore.searchResults = data.items
      modelStore.catalogTotal = data.total
      modelStore.catalogPage = data.page
      modelStore.catalogHasMore = data.has_more
      modelStore.searchHasSearched = true
      modelStore.searchLastQuery = 'org'
      return data
    })
    await wrapper.find('button[data-label="Next"]').trigger('click')
    await flushPromises()

    expect(wrapper.get('.empty-stub h2').text()).toContain('No results')
    expect(wrapper.find('.catalog-results').exists()).toBe(false)
    expect(
      wrapper.findAll('[role="status"]').some((node) => node.text().includes('result loaded')),
    ).toBe(false)
    expect(focus).not.toHaveBeenCalled()
  })

  it('shows projector selector and downloads the selected mmproj for vision GGUF models', async () => {
    const wrapper = await mountAndSearch(() => catalogHfResult({ withProjector: true }))

    const projector = wrapper.find('.install-variant__projector select')
    expect(projector.exists()).toBe(true)
    expect(projector.attributes('data-option-count')).toBe('3')
    expect(projector.element.value).toBe('mmproj-F16.gguf')

    await projector.setValue('mmproj-F32.gguf')
    await flushPromises()

    const downloadBtn = wrapper.find('button[data-label="Download"]')
    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadGgufBundle).toHaveBeenCalledWith(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      'mmproj-F32.gguf',
      90,
      null,
      0,
      null,
      0,
      null,
      0,
    )
  })

  it('hides projector selector when the repo has no mmproj files', async () => {
    const wrapper = await mountAndSearch()
    expect(wrapper.find('.install-variant__projector').exists()).toBe(false)
  })

  it('shows MTP draft selector and downloads the default Q8_0 companion', async () => {
    const wrapper = await mountAndSearch(() => catalogHfResult({ withMtp: true }))

    const mtpSelect = wrapper
      .findAll('select')
      .find((el) => (el.attributes('id') || '').startsWith('catalog-mtp-'))
    expect(mtpSelect).toBeTruthy()
    expect(mtpSelect.attributes('data-option-count')).toBe('3')
    expect(mtpSelect.element.value).toBe('MTP/mtp-model-Q8_0.gguf')

    const downloadBtn = wrapper.find('button[data-label="Download"]')
    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadGgufBundle).toHaveBeenCalledWith(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      null,
      0,
      'MTP/mtp-model-Q8_0.gguf',
      80,
      null,
      0,
      null,
      0,
    )
  })

  it('downloads the selected MTP draft when changed from the default', async () => {
    const wrapper = await mountAndSearch(() => catalogHfResult({ withMtp: true }))

    const mtpSelect = wrapper
      .findAll('select')
      .find((el) => (el.attributes('id') || '').startsWith('catalog-mtp-'))
    await mtpSelect.setValue('MTP/mtp-model-Q4_0.gguf')
    await flushPromises()

    const downloadBtn = wrapper.find('button[data-label="Download"]')
    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadGgufBundle).toHaveBeenCalledWith(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      null,
      0,
      'MTP/mtp-model-Q4_0.gguf',
      40,
      null,
      0,
      null,
      0,
    )
  })

  it('shows DFlash draft selector and downloads the BF16 companion', async () => {
    const wrapper = await mountAndSearch(() => catalogHfResult({ withDflash: true }))

    expect(wrapper.text()).toContain('DFlash')
    const dflashSelect = wrapper
      .findAll('select')
      .find((el) => (el.attributes('id') || '').startsWith('catalog-dflash-'))
    expect(dflashSelect).toBeTruthy()
    expect(dflashSelect.element.value).toBe('laguna-s-2.1-DFlash-BF16.gguf')

    const downloadBtn = wrapper.find('button[data-label="Download"]')
    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadGgufBundle).toHaveBeenCalledWith(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      null,
      0,
      null,
      0,
      'laguna-s-2.1-DFlash-BF16.gguf',
      2200,
      null,
      0,
    )
  })

  it('opens multi-quant variants in a modal instead of listing them on the card', async () => {
    const wrapper = await mountAndSearch(() => catalogHfResult({ variantCount: 3 }))

    expect(wrapper.find('.install-variant--summary').exists()).toBe(true)
    expect(wrapper.find('button[data-label="Download"]').exists()).toBe(false)

    const browseBtn = wrapper.find('button[data-label="Browse quants"]')
    expect(browseBtn.exists()).toBe(true)
    await browseBtn.trigger('click')
    await flushPromises()

    const dialog = wrapper.find('.dialog-stub')
    expect(dialog.exists()).toBe(true)
    expect(dialog.attributes('data-header')).toContain('Quantizations')
    expect(dialog.findAll('.install-variant')).toHaveLength(3)

    const downloadBtn = dialog.find('button[data-label="Download"]')
    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadGgufBundle).toHaveBeenCalledWith(
      'org/model',
      'Q4_K_M',
      [{ filename: 'model-Q4_K_M.gguf', size: 100 }],
      'text-generation',
      null,
      0,
      null,
      0,
      null,
      0,
      null,
      0,
    )
  })

  it('shows Configure for already downloaded variants', async () => {
    modelStore.allQuantizations = [
      {
        id: 'org--model--Q4_K_M',
        huggingface_id: 'org/model',
        quantization: 'Q4_K_M',
        filename: 'model-Q4_K_M.gguf',
      },
    ]

    const wrapper = await mountAndSearch()
    const configureBtn = wrapper.find('button[data-label="Configure"]')
    expect(configureBtn.exists()).toBe(true)
    expect(wrapper.find('button[data-label="Download"]').exists()).toBe(false)

    await configureBtn.trigger('click')
    expect(routerPush).toHaveBeenCalledWith('/models/org--model--Q4_K_M/config')
  })

  it('lets downloaded variants reconfigure projector and MTP companions', async () => {
    modelStore.allQuantizations = [
      {
        id: 'org--model--Q4_K_M',
        huggingface_id: 'org/model',
        quantization: 'Q4_K_M',
        filename: 'model-Q4_K_M.gguf',
        mmproj_filename: 'mmproj-F16.gguf',
        mtp_filename: 'MTP/mtp-model-Q8_0.gguf',
      },
    ]

    const wrapper = await mountAndSearch(() =>
      catalogHfResult({ withProjector: true, withMtp: true }),
    )

    const projector = wrapper
      .findAll('select')
      .find((el) => (el.attributes('id') || '').startsWith('catalog-projector-'))
    const mtpSelect = wrapper
      .findAll('select')
      .find((el) => (el.attributes('id') || '').startsWith('catalog-mtp-'))
    expect(projector).toBeTruthy()
    expect(mtpSelect).toBeTruthy()
    expect(projector.element.value).toBe('mmproj-F16.gguf')
    expect(mtpSelect.element.value).toBe('MTP/mtp-model-Q8_0.gguf')
    expect(wrapper.find('button[data-label="Apply projector"]').exists()).toBe(false)
    expect(wrapper.find('button[data-label="Apply MTP"]').exists()).toBe(false)

    await projector.setValue('mmproj-F32.gguf')
    await flushPromises()
    const applyProjector = wrapper.find('button[data-label="Apply projector"]')
    expect(applyProjector.exists()).toBe(true)
    await applyProjector.trigger('click')
    await flushPromises()
    expect(updateModelProjector).toHaveBeenCalledWith('org--model--Q4_K_M', 'mmproj-F32.gguf', 90)

    await mtpSelect.setValue('MTP/mtp-model-Q4_0.gguf')
    await flushPromises()
    const applyMtp = wrapper.find('button[data-label="Apply MTP"]')
    expect(applyMtp.exists()).toBe(true)
    await applyMtp.trigger('click')
    await flushPromises()
    expect(updateModelMtp).toHaveBeenCalledWith('org--model--Q4_K_M', 'MTP/mtp-model-Q4_0.gguf', 40)
  })

  it('shows scan metrics and gated CTA when token is missing', async () => {
    modelStore.hasHuggingfaceToken = false
    const wrapper = await mountAndSearch(() => catalogHfResult({ gated: true }))

    const meta = wrapper.find('.catalog-card__meta')
    expect(meta.exists()).toBe(true)
    expect(meta.text()).toContain('1.2K')
    expect(meta.text()).toContain('45')
    expect(wrapper.find('.catalog-gated-cta').exists()).toBe(true)
    expect(wrapper.find('button[data-label="Set token"]').exists()).toBe(true)
    expect(wrapper.text()).not.toContain('single_file')
  })

  it('keeps previous results visible while a follow-up search is loading', async () => {
    const wrapper = await mountAndSearch()
    expect(wrapper.find('.catalog-card').exists()).toBe(true)

    searchCatalog.mockImplementation(() => {
      modelStore.searchLoading = true
      return new Promise((resolve) => {
        settlePendingSearch = (data) => {
          modelStore.searchResults = data.items
          modelStore.catalogTotal = data.total
          modelStore.searchLoading = false
          resolve(data)
        }
      })
    })

    const searchBtn = wrapper
      .findAll('button')
      .find((btn) => btn.attributes('data-label') === 'Search')
    await searchBtn.trigger('click')
    await flushPromises()

    expect(wrapper.find('.catalog-card').exists()).toBe(true)
    expect(wrapper.find('.catalog-results--loading').exists()).toBe(true)
    expect(wrapper.find('.catalog-results__status').exists()).toBe(true)

    settlePendingSearch({
      items: [catalogHfResult()],
      total: 1,
      page: 1,
      has_more: false,
      provider_status: {},
    })
    settlePendingSearch = null
    await flushPromises()
    expect(wrapper.find('.catalog-results--loading').exists()).toBe(false)
  })

  it('opens audio.cpp install dialog with family override for direct packages', async () => {
    const wrapper = await mountAndSearch(() => catalogAudioResult({ method: 'direct' }))

    expect(wrapper.text()).toContain('result')
    expect(wrapper.text()).not.toContain('verified result')
    expect(wrapper.text()).toContain('qwen3_asr')
    expect(wrapper.text()).toContain('asr')

    const installBtn = wrapper.find('button[data-label="Install"]')
    expect(installBtn.exists()).toBe(true)
    await installBtn.trigger('click')
    await flushPromises()

    const dialog = wrapper.find('.dialog-stub')
    expect(dialog.exists()).toBe(true)
    expect(dialog.attributes('data-header')).toBe('Install audio.cpp package')
    expect(dialog.text()).toContain('Family override')
    expect(dialog.text()).not.toContain('Source file')

    const familyInput = dialog
      .findAll('input')
      .find((el) => el.attributes('placeholder')?.includes('Detected'))
    expect(familyInput).toBeTruthy()
    expect(familyInput.element.value).toBe('qwen3_asr')

    await dialog.find('button[data-label="Start install"]').trigger('click')
    await flushPromises()

    expect(installCatalogModel).toHaveBeenCalledWith(
      expect.objectContaining({ provider: 'audio_cpp', family: 'qwen3_asr' }),
      expect.objectContaining({ method: 'direct' }),
      expect.objectContaining({ family: 'qwen3_asr' }),
    )
  })

  it('keeps audio.cpp installs busy until their task completes and refreshes the card', async () => {
    installCatalogModel.mockResolvedValue({ task_id: 'audio-install-1' })
    const wrapper = await mountAndSearch(() => catalogAudioResult({ method: 'direct' }))

    fetchModels.mockImplementation(async () => {
      modelStore.allQuantizations = [
        {
          id: 'audio-cpp--Qwen3-ASR-0.6B',
          source: { id: 'Qwen3-ASR-0.6B' },
        },
      ]
    })

    await wrapper.find('button[data-label="Install"]').trigger('click')
    await flushPromises()
    await wrapper.find('.dialog-stub button[data-label="Start install"]').trigger('click')
    await flushPromises()

    const installingButton = wrapper.find('button[data-label="Install"]')
    expect(installingButton.attributes('data-loading')).toBe('1')
    expect(installingButton.attributes('disabled')).toBeDefined()

    const progressStore = useProgressStore()
    progressStore.handleEvent('task_updated', {
      task_id: 'audio-install-1',
      type: 'audio_model_install',
      status: 'completed',
      progress: 100,
      metadata: { package_id: 'Qwen3-ASR-0.6B' },
    })
    await flushPromises()

    expect(wrapper.find('button[data-label="Install"]').exists()).toBe(false)
    expect(wrapper.find('button[data-label="Configure"]').exists()).toBe(true)
  })

  it('shows Configure for previously installed audio.cpp packages', async () => {
    modelStore.allQuantizations = [
      {
        id: 'audio-cpp--Qwen3-ASR-0.6B',
        source: { id: 'Qwen3-ASR-0.6B' },
      },
    ]
    const wrapper = await mountAndSearch(() => catalogAudioResult({ method: 'direct' }))

    expect(wrapper.find('button[data-label="Install"]').exists()).toBe(false)
    expect(wrapper.find('button[data-label="Configure"]').exists()).toBe(true)
  })

  it('shows converter source inputs for audio.cpp packages that need them', async () => {
    const wrapper = await mountAndSearch(() =>
      catalogAudioResult({
        method: 'converter',
        family: 'citrinet',
        external_inputs_required: true,
      }),
    )

    await wrapper.find('button[data-label="Install"]').trigger('click')
    await flushPromises()

    const dialog = wrapper.find('.dialog-stub')
    expect(dialog.attributes('data-header')).toBe('Prepare audio.cpp package')
    expect(dialog.text()).toContain('Source file')
    expect(dialog.text()).toContain('Source directory')
  })

  it('filters catalog search by install_method facet', async () => {
    modelStore.catalogFacets = {
      install_methods: ['direct', 'composite', 'converter'],
      tasks: ['asr', 'tts'],
    }
    const wrapper = await mountAndSearch(() => catalogAudioResult())

    const methodSelect = wrapper
      .findAll('select.dropdown-stub')
      .find((el) => Array.from(el.element.options || []).some((opt) => opt.value === 'composite'))
    expect(methodSelect).toBeTruthy()
    await methodSelect.setValue('composite')
    await flushPromises()

    const searchBtn = wrapper
      .findAll('button')
      .find((btn) => btn.attributes('data-label') === 'Search')
    await searchBtn.trigger('click')
    await flushPromises()

    expect(searchCatalog).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({
        filters: expect.objectContaining({ install_method: 'composite' }),
      }),
    )
  })

  it('shows gated CTA for gated audio.cpp packages without a token', async () => {
    modelStore.hasHuggingfaceToken = false
    const wrapper = await mountAndSearch(() =>
      catalogAudioResult({ gated: true, family: 'pocket_tts', tasks: ['tts'] }),
    )
    expect(wrapper.text()).toContain('Gated')
    expect(wrapper.find('.catalog-gated-cta').exists()).toBe(true)
  })

  it('reconciles catalog download pending state using Hugging Face repo ids', async () => {
    const wrapper = await mountAndSearch()
    const progressStore = useProgressStore()
    downloadGgufBundle.mockImplementation(
      () =>
        new Promise((resolve) => {
          settlePendingDownload = resolve
        }),
    )

    const downloadBtn = wrapper.find('button[data-label="Download"]')
    await downloadBtn.trigger('click')
    await flushPromises()

    expect(downloadBtn.attributes('data-loading')).toBe('1')

    progressStore.handleEvent('task_created', {
      task_id: 'download_gguf_bundle_org_model_Q4_K_M_1',
      type: 'download',
      status: 'running',
      progress: 0,
      metadata: {
        huggingface_id: 'org/model',
        quantization: 'Q4_K_M',
      },
    })
    await flushPromises()

    progressStore.handleEvent('task_updated', {
      task_id: 'download_gguf_bundle_org_model_Q4_K_M_1',
      type: 'download',
      status: 'completed',
      progress: 100,
      metadata: {
        huggingface_id: 'org/model',
        quantization: 'Q4_K_M',
      },
    })
    await flushPromises()

    const refreshedBtn = wrapper.find('button[data-label="Download"]')
    expect(refreshedBtn.attributes('data-loading')).toBe('0')
  })

  it('renders one page header with the import action and result-count meta', async () => {
    const wrapper = await mountAndSearch()

    expect(wrapper.get('.page-header h1').text()).toBe('Search models')
    expect(wrapper.get('.page-header details summary').attributes('aria-label')).toBe(
      'About Search models',
    )
    expect(wrapper.get('button[data-label="Import audio bundle"]').exists()).toBe(true)
    expect(wrapper.get('.page-header__meta').text()).toContain('1 result')
    expect(wrapper.get('.page-section__title').text()).toBe('Search results')
    wrapper.unmount()
  })

  it('guides an empty search with examples and runs the chosen example', async () => {
    modelStore.searchQuery = ''
    modelStore.searchResults = []
    modelStore.searchHasSearched = false
    modelStore.searchLastQuery = ''
    const wrapper = mountCatalogSearch()
    await flushPromises()

    expect(wrapper.get('.empty-stub h2').text()).toBe('Search the model catalog')
    expect(wrapper.text()).toContain('start from an example')
    const example = wrapper
      .findAll('button')
      .find((button) => button.attributes('data-label') === 'Try Qwen3')
    expect(example).toBeTruthy()

    searchCatalog.mockClear()
    await example.trigger('click')
    await flushPromises()

    expect(searchCatalog).toHaveBeenCalledWith('Qwen3', expect.any(Object))
    wrapper.unmount()
  })

  it('shows provider unavailability in the shared state banner', async () => {
    searchCatalog.mockImplementation(async () => {
      modelStore.catalogProviderStatus = {
        huggingface: { available: false, reason: 'rate limited' },
      }
      modelStore.searchResults = []
      modelStore.catalogTotal = 0
      modelStore.searchHasSearched = true
      modelStore.searchLastQuery = 'org'
      return { items: [], total: 0, page: 1, has_more: false, provider_status: {} }
    })
    const wrapper = mountCatalogSearch()
    await flushPromises()
    const searchBtn = wrapper
      .findAll('button')
      .find((btn) => btn.attributes('data-label') === 'Search')
    await searchBtn.trigger('click')
    await flushPromises()

    expect(wrapper.get('.state-banner--warning').text()).toContain('huggingface unavailable')
    expect(wrapper.get('.state-banner--warning').text()).toContain('rate limited')
    wrapper.unmount()
  })

  it('offers retry and import when the search request fails', async () => {
    searchCatalog.mockRejectedValue(new Error('Catalog offline'))
    const wrapper = mountCatalogSearch()
    await flushPromises()
    const searchBtn = wrapper
      .findAll('button')
      .find((btn) => btn.attributes('data-label') === 'Search')
    await searchBtn.trigger('click')
    await flushPromises()

    expect(wrapper.get('.empty-stub h2').text()).toBe('Could not search')
    expect(wrapper.get('.empty-stub').text()).toContain('Catalog offline')
    expect(wrapper.get('.empty-stub').attributes('role')).toBe('alert')
    expect(wrapper.get('.empty-stub').text()).toContain('Retry')
    wrapper.unmount()
  })

  it('opens the audio import dialog from the page header', async () => {
    const wrapper = mountCatalogSearch()
    await flushPromises()
    await wrapper.get('button[data-label="Import audio bundle"]').trigger('click')
    await flushPromises()

    const dialog = wrapper.get('.dialog-stub')
    expect(dialog.attributes('data-header')).toBe('Import prepared audio.cpp bundle')
    expect(dialog.text()).toContain('Local directory')
    wrapper.unmount()
  })

  it('shows a dismissible token notice and hides it after dismissal', async () => {
    modelStore.hasHuggingfaceToken = false
    const wrapper = mountCatalogSearch()
    await flushPromises()

    expect(wrapper.get('.huggingface-token-notice').text()).toContain('Hugging Face token')
    await wrapper
      .findAll('button')
      .find((button) => button.attributes('data-label') === 'Dismiss')
      .trigger('click')
    await flushPromises()

    expect(wrapper.find('.huggingface-token-notice').exists()).toBe(false)
    wrapper.unmount()
  })

  it('downloads a media weights recipe from Search, then Configure opens its Model Config', async () => {
    installCatalogModel.mockResolvedValue({
      task_id: 'media-install-1',
      model_id: 'taskgen-media_engine-minimax_h3_ref2va_turbo8',
    })
    const wrapper = await mountAndSearch(() => catalogMediaResult())

    expect(wrapper.find('button[data-label="Install"]').exists()).toBe(false)
    const download = wrapper.find('button[data-label="Download"]')
    expect(download.exists()).toBe(true)
    await download.trigger('click')
    await flushPromises()

    expect(installCatalogModel).toHaveBeenCalledWith(
      expect.objectContaining({ provider: 'media_weights' }),
      expect.objectContaining({ id: 'minimax_h3_ref2va_turbo8', method: 'media_bundle' }),
      {},
    )
    expect(wrapper.find('button[data-label="Download"]').attributes('data-loading')).toBe('1')

    fetchModels.mockImplementation(async () => {
      modelStore.allQuantizations = [
        {
          id: 'taskgen-media_engine-minimax_h3_ref2va_turbo8',
          task_generation: {
            managed: true,
            catalog_id: 'minimax_h3_ref2va_turbo8',
            kind: 'video',
            preset_id: 'minimax_h3_ref2va_turbo8',
          },
        },
      ]
    })
    const progressStore = useProgressStore()
    progressStore.handleEvent('task_updated', {
      task_id: 'media-install-1',
      type: 'media_weights_install',
      status: 'completed',
      progress: 100,
      metadata: {
        provider_item_id: 'media_engine--minimax_h3_ref2va_turbo8',
        bundle_id: 'minimax_h3_ref2va_turbo8',
        model_id: 'taskgen-media_engine-minimax_h3_ref2va_turbo8',
      },
    })
    await flushPromises()

    expect(wrapper.find('button[data-label="Download"]').exists()).toBe(false)
    const configure = wrapper.find('button[data-label="Configure"]')
    expect(configure.exists()).toBe(true)
    await configure.trigger('click')
    await flushPromises()
    expect(routerPush).toHaveBeenCalledWith(
      '/models/taskgen-media_engine-minimax_h3_ref2va_turbo8/config',
    )
  })

  it('shows task-generation filters for media recipes in Search', async () => {
    modelStore.catalogFacets = {
      tasks: ['text-to-image', 'text-to-video'],
      install_methods: ['media_bundle'],
      engines: ['media_engine'],
      output_modalities: ['image', 'video', 'audio'],
    }
    const wrapper = await mountAndSearch(() => catalogMediaResult())
    const text = wrapper.text()
    expect(text).toContain('Image generation')
    expect(text).toContain('Video generation')
    expect(text).toContain('Media weights')
    const taskSelect = wrapper
      .findAll('select.dropdown-stub')
      .find((el) =>
        Array.from(el.element.options || []).some((opt) => opt.value === 'text-to-video'),
      )
    expect(taskSelect).toBeTruthy()
  })

  it('shows Configure for a previously downloaded media weights model', async () => {
    modelStore.allQuantizations = [
      {
        id: 'taskgen-media_engine-minimax_h3_ref2va_turbo8',
        task_generation: {
          managed: true,
          catalog_id: 'minimax_h3_ref2va_turbo8',
          preset_id: 'minimax_h3_ref2va_turbo8',
        },
      },
    ]
    const wrapper = await mountAndSearch(() => catalogMediaResult({ installed: true }))
    const configure = wrapper.find('button[data-label="Configure"]')
    expect(configure.exists()).toBe(true)
    await configure.trigger('click')
    expect(routerPush).toHaveBeenCalledWith(
      '/models/taskgen-media_engine-minimax_h3_ref2va_turbo8/config',
    )
  })
})

function catalogMediaResult({ installed = false } = {}) {
  return {
    id: 'media_weights:media_engine--minimax_h3_ref2va_turbo8',
    provider: 'media_weights',
    provider_item_id: 'media_engine--minimax_h3_ref2va_turbo8',
    display_name: 'MiniMax H3 Ref2VA · Turbo 8',
    description: 'Video generation task model.',
    artifact_format: 'safetensors',
    package_kind: 'media_bundle',
    family: 'Media engine',
    tasks: ['text-to-video'],
    compatible_engines: ['media_engine'],
    input_modalities: ['text', 'image'],
    output_modalities: ['video', 'audio'],
    source: {
      provider: 'huggingface',
      id: 'Comfy-Org/MiniMax-H3',
      repo_id: 'Comfy-Org/MiniMax-H3',
      url: 'https://huggingface.co/Comfy-Org/MiniMax-H3',
    },
    size_bytes: 59484346203,
    features: ['media-weights', 'task-generation'],
    metadata: {
      provider_label: 'Media weights',
      featured: true,
      raw: { catalog_id: 'minimax_h3_ref2va_turbo8' },
      preset_id: 'minimax_h3_ref2va_turbo8',
      kind: 'video',
      task: 'text-to-video',
      model_id: 'taskgen-media_engine-minimax_h3_ref2va_turbo8',
      installed,
      files_total: 7,
      files_present: installed ? 7 : 0,
      missing_files: installed ? 0 : 7,
    },
    install_variants: [
      {
        id: 'minimax_h3_ref2va_turbo8',
        label: 'Pinned media bundle',
        method: 'media_bundle',
        method_label: 'Media weights',
        method_hint: 'Downloads only the pinned files this recipe needs.',
        format: 'safetensors',
        installable: true,
        default: true,
        size_bytes: 59484346203,
        files: [{ role: 'media_weight', filename: 'tokenizer.json', size: 7032403 }],
        installed,
        installed_files: installed ? 7 : 0,
        missing_files: installed ? 0 : 7,
        model_id: 'taskgen-media_engine-minimax_h3_ref2va_turbo8',
      },
    ],
  }
}
