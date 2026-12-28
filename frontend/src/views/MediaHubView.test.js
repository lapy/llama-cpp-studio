import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { defineComponent, nextTick, reactive } from 'vue'
import { createPinia, setActivePinia } from 'pinia'

const toastAdd = vi.fn()
const confirmRequire = vi.fn()
const push = vi.fn()
const replace = vi.fn()
const route = reactive({ name: 'media', path: '/media', query: {} })

vi.mock('vue-router', () => ({
  useRoute: () => route,
  useRouter: () => ({ replace, push }),
  RouterLink: {
    props: ['to'],
    template: `<a :href="typeof to === 'string' ? to : to?.path"><slot /></a>`,
  },
}))

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: (...args) => confirmRequire(...args) }),
}))

vi.mock('@/api/media', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    fetchMediaPresets: vi.fn(),
    uploadMediaAsset: vi.fn(),
    createMediaJob: vi.fn(),
    fetchMediaJobs: vi.fn(),
    fetchMediaJob: vi.fn(),
    cancelMediaJob: vi.fn(),
    deleteMediaJob: vi.fn(),
    uploadAudioResult: vi.fn(),
    fetchAudioResults: vi.fn(),
    deleteAudioResult: vi.fn(),
  }
})

import * as mediaApi from '@/api/media'
import { useAudioGalleryStore } from '@/stores/audioGallery'
import MediaHubView from './MediaHubView.vue'
import MediaWorkspace from './MediaWorkspace.vue'

enableAutoUnmount(afterEach)

const {
  fetchMediaPresets,
  fetchMediaJobs,
  deleteMediaJob,
  uploadAudioResult,
  fetchAudioResults,
  deleteAudioResult,
} = mediaApi

// ---------------------------------------------------------------------------
// Generic fixtures — no installed engine id, label, preset, or task list.
// ---------------------------------------------------------------------------

const PRESETS = {
  ready: true,
  capabilities: [
    {
      engine_id: 'engine-a',
      engine_label: 'Engine A',
      ready: true,
      probed_at: '2026-01-01T12:00:00.000Z',
      checks: [{ id: 'binary', label: 'Binary probe', status: 'ok', detail: 'binary found' }],
    },
  ],
  presets: [
    {
      id: 'preset-video',
      label: 'Video Preset',
      description: 'Short test clips.',
      kind: 'video',
      kind_label: 'Video',
      engine_id: 'engine-a',
      engine_label: 'Engine A',
      subcommand: ['video'],
      defaults: { steps: 10 },
      params: [
        {
          key: 'aspect_ratio',
          label: 'Aspect ratio',
          type: 'enum',
          choices: ['wide', 'tall'],
          default: 'wide',
        },
        {
          key: 'duration',
          label: 'Duration',
          type: 'integer',
          min: 2,
          max: 9,
          step: 1,
          default: 4,
        },
        { key: 'steps', label: 'Steps', type: 'integer', min: 2, max: 20, step: 1, default: 10 },
        { key: 'flag', label: 'Flag', type: 'boolean', default: false },
        { key: 'seed', label: 'Seed', type: 'string', default: 'auto' },
      ],
      allowed_gpu_profiles: ['gpu-quad', 'gpu-dual'],
      max_reference_images: 2,
      prompt: { label: 'Prompt', required: true, max_length: 200 },
      output: {
        mode: 'file',
        artifact: 'output.mp4',
        mime_type: 'video/mp4',
        media_kind: 'video',
      },
      stages: [],
    },
  ],
  gpu_profiles: [
    {
      id: 'gpu-quad',
      label: '4× Test GPU TP4',
      engine_id: 'engine-a',
      devices: [0, 1, 2, 3],
      flags: [],
      safety_floor_mib: 1024,
      evicts: [],
      leased: false,
    },
    {
      id: 'gpu-dual',
      label: '2× Test GPU TP2',
      engine_id: 'engine-a',
      devices: [0, 1],
      flags: [],
      safety_floor_mib: 512,
      evicts: [],
      leased: false,
    },
  ],
}

const REUSE_PARAMS = {
  prompt: 'Restored harbor at dusk',
  ref_asset_ids: ['asset-ref-a', 'asset-ref-b'],
  aspect_ratio: 'tall',
  duration: 7,
  steps: 15,
  flag: true,
  seed: 'keep-me',
}

function visualJob(overrides = {}) {
  const id = overrides.id || 'job-video-0001'
  const params = overrides.params || REUSE_PARAMS
  const base = {
    id,
    kind: 'video',
    status: 'completed',
    preset_id: 'preset-video',
    engine_id: 'engine-a',
    gpu_profile: 'gpu-dual',
    gpu_profile_label: '2× Test GPU TP2',
    progress: { stage: '', step: null, total_steps: null, elapsed_s: 8, message: null },
    progress_json: null,
    pid: null,
    pgid: null,
    artifact_path: `jobs/${id}/output.mp4`,
    artifact_url: `/api/media/artifacts/${id}`,
    media_meta: { duration: 5.17 },
    media_meta_json: null,
    error: null,
    created_at: '2026-01-01T12:00:00.000Z',
    started_at: '2026-01-01T12:00:00.000Z',
    finished_at: '2026-01-01T12:00:08.000Z',
    events_url: `/api/media/jobs/${id}/events`,
    ...overrides,
  }
  return { ...base, params, params_json: JSON.stringify(params) }
}

function audioResult(overrides = {}) {
  const id = overrides.id || 'audio-0001'
  return {
    id,
    kind: 'audio',
    label: 'Narration take',
    filename: 'narration.wav',
    mime_type: 'audio/wav',
    size: 2048,
    duration_s: 2.5,
    model_id: 'audio/tts',
    model_label: 'TTS Demo',
    task: 'tts',
    task_label: 'Speech',
    prompt: 'A calm narrator',
    input: { text: 'A calm narrator' },
    sample_rate: 24000,
    channels: 1,
    created_at: '2026-01-02T03:04:05.000Z',
    url: `/api/media/audio-results/${id}/audio`,
    ...overrides,
  }
}

function savedAudioResult(payload, overrides = {}) {
  const id = overrides.id || `saved-${payload.filename || 'audio.wav'}`
  return audioResult({
    id,
    label: payload.label,
    filename: payload.filename,
    model_id: payload.model_id,
    model_label: payload.model_label,
    task: payload.task,
    task_label: payload.task_label,
    prompt: payload.prompt,
    input: payload.input,
    sample_rate: payload.sample_rate,
    channels: payload.channels,
    url: `/api/media/audio-results/${id}/audio`,
    ...overrides,
  })
}

function audioResultEvent(overrides = {}) {
  return {
    clips: [
      {
        blob: new Blob(['wav-bytes'], { type: 'audio/wav' }),
        filename: 'audio.wav',
        label: 'Speech',
        sample_rate: 24000,
        channels: 1,
      },
    ],
    meta: { sample_rate: 24000, channels: 1 },
    model_id: 'audio/tts',
    model_label: 'TTS Demo',
    task: 'tts',
    task_label: 'Speech',
    input: { text: 'Hello there' },
    ...overrides,
  }
}

// ---------------------------------------------------------------------------
// PrimeVue stubs used by the real embedded MediaWorkspace/gallery children.
// ---------------------------------------------------------------------------

const ButtonStub = {
  name: 'Button',
  inheritAttrs: false,
  props: {
    label: { type: String, default: '' },
    icon: String,
    loading: Boolean,
    disabled: Boolean,
    severity: String,
    outlined: Boolean,
    text: Boolean,
    rounded: Boolean,
    size: String,
    type: String,
  },
  emits: ['click'],
  template:
    '<button v-bind="$attrs" :type="type || \'button\'" :disabled="disabled || loading" @click="$emit(\'click\', $event)"><slot />{{ label }}</button>',
}

const TagStub = {
  name: 'Tag',
  props: {
    value: { type: [String, Number], default: '' },
    severity: { type: String, default: 'secondary' },
  },
  template: '<span class="p-tag" :data-severity="severity">{{ value }}</span>',
}

const SelectStub = {
  name: 'Select',
  inheritAttrs: false,
  props: {
    modelValue: { type: [String, Number, Boolean], default: '' },
    options: { type: Array, default: () => [] },
    optionLabel: { type: String, default: 'label' },
    optionValue: { type: String, default: 'value' },
    placeholder: { type: String, default: '' },
    inputId: { type: String, default: '' },
    disabled: Boolean,
    invalid: Boolean,
    showClear: Boolean,
  },
  emits: ['update:modelValue'],
  computed: {
    normalizedOptions() {
      return (this.options || []).map((option) => {
        if (option && typeof option === 'object') {
          return { value: option.value, label: String(option.label ?? option.value) }
        }
        return { value: option, label: String(option) }
      })
    },
  },
  methods: {
    onChange(event) {
      const raw = event.target.value
      const match = this.normalizedOptions.find((option) => String(option.value) === String(raw))
      this.$emit('update:modelValue', match ? match.value : raw)
    },
  },
  template: `
    <select
      v-bind="$attrs"
      :id="inputId"
      :value="modelValue ?? ''"
      :disabled="disabled"
      @change="onChange"
    >
      <option v-if="placeholder && modelValue === ''" value="" disabled>{{ placeholder }}</option>
      <option
        v-for="option in normalizedOptions"
        :key="String(option.value)"
        :value="String(option.value)"
      >
        {{ option.label }}
      </option>
    </select>
  `,
}

const InputNumberStub = {
  name: 'InputNumber',
  inheritAttrs: false,
  props: {
    modelValue: { type: [Number, String, null], default: null },
    inputId: { type: String, default: '' },
    min: { type: [Number, String], default: undefined },
    max: { type: [Number, String], default: undefined },
    step: { type: [Number, String], default: undefined },
    disabled: Boolean,
    invalid: Boolean,
    useGrouping: Boolean,
    minFractionDigits: Number,
    maxFractionDigits: Number,
  },
  emits: ['update:modelValue'],
  methods: {
    onInput(event) {
      const raw = event.target.value
      this.$emit('update:modelValue', raw === '' ? null : Number(raw))
    },
  },
  template: `
    <input
      v-bind="$attrs"
      :id="inputId"
      type="number"
      :min="min"
      :max="max"
      :step="step"
      :value="modelValue ?? ''"
      :disabled="disabled"
      @input="onInput"
    />
  `,
}

const InputTextStub = {
  name: 'InputText',
  inheritAttrs: false,
  props: {
    modelValue: { type: [String, Number], default: '' },
    id: { type: String, default: '' },
    placeholder: { type: String, default: '' },
    disabled: Boolean,
    invalid: Boolean,
  },
  emits: ['update:modelValue'],
  template: `
    <input
      v-bind="$attrs"
      :id="id"
      type="text"
      :value="modelValue ?? ''"
      :placeholder="placeholder"
      :disabled="disabled"
      @input="$emit('update:modelValue', $event.target.value)"
    />
  `,
}

const ToggleSwitchStub = {
  name: 'ToggleSwitch',
  inheritAttrs: false,
  props: {
    modelValue: { type: Boolean, default: false },
    inputId: { type: String, default: '' },
    disabled: Boolean,
    invalid: Boolean,
  },
  emits: ['update:modelValue'],
  template: `
    <input
      v-bind="$attrs"
      :id="inputId"
      type="checkbox"
      role="switch"
      :checked="Boolean(modelValue)"
      :disabled="disabled"
      @change="$emit('update:modelValue', $event.target.checked)"
    />
  `,
}

const LoadingStateStub = {
  name: 'LoadingState',
  props: { message: { type: String, default: '' } },
  template: '<div class="loading-stub" role="status">{{ message }}</div>',
}

const AudioWorkspaceStub = defineComponent({
  name: 'AudioWorkspace',
  props: { embedded: { type: Boolean, default: false } },
  emits: ['result'],
  template: `<section data-testid="audio-workspace-stub" :data-embedded="embedded ? 'true' : 'false'"><h2>Audio</h2></section>`,
})

const mountStubs = {
  AudioWorkspace: AudioWorkspaceStub,
  Button: ButtonStub,
  Tag: TagStub,
  Select: SelectStub,
  InputNumber: InputNumberStub,
  InputText: InputTextStub,
  ToggleSwitch: ToggleSwitchStub,
  LoadingState: LoadingStateStub,
}

function mountHub() {
  return mount(MediaHubView, {
    attachTo: document.body,
    global: { stubs: mountStubs },
  })
}

async function mountReady() {
  const wrapper = mountHub()
  await flushPromises()
  await nextTick()
  return wrapper
}

function hubTabs(wrapper) {
  return wrapper.get('[role="tablist"][aria-label="Media sections"]').findAll('[role="tab"]')
}

function tabNamed(wrapper, label) {
  return hubTabs(wrapper).find((tab) => tab.text() === label)
}

function toastEntry(summary) {
  return toastAdd.mock.calls.map(([entry]) => entry).find((entry) => entry.summary === summary)
}

let completedPage
let audioPage

beforeEach(() => {
  setActivePinia(createPinia())
  route.name = 'media'
  route.path = '/media'
  route.query = {}
  toastAdd.mockReset()
  confirmRequire.mockReset()
  push.mockReset()
  replace.mockReset().mockImplementation(async (location = {}) => {
    route.query = location.query ? { ...location.query } : { ...route.query }
  })

  completedPage = { items: [], total: 0, limit: 50, offset: 0 }
  audioPage = { items: [], total: 0, limit: 50, offset: 0 }

  fetchMediaPresets.mockReset().mockResolvedValue(PRESETS)
  fetchMediaJobs.mockReset().mockImplementation(async (query = {}) => {
    if (query.status === 'completed') return completedPage
    return { items: [], total: 0, limit: 20, offset: 0 }
  })
  deleteMediaJob.mockReset().mockResolvedValue(undefined)
  uploadAudioResult.mockReset()
  fetchAudioResults.mockReset().mockImplementation(async () => audioPage)
  deleteAudioResult.mockReset().mockResolvedValue(undefined)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('MediaHubView', () => {
  it('defaults to Generate with a single Media h1 and the embedded composer', async () => {
    const wrapper = await mountReady()

    expect(wrapper.findAll('h1')).toHaveLength(1)
    expect(wrapper.get('h1').text()).toBe('Media')
    expect(wrapper.get('.page-header__description').text()).toContain(
      'Generate audio, images, and video in one place. Completed outputs live in Gallery.',
    )
    const tabs = hubTabs(wrapper)
    expect(tabs.map((tab) => tab.text())).toEqual(['Audio', 'Generate', 'Gallery'])
    expect(tabs[1].attributes('aria-selected')).toBe('true')
    expect(tabs[1].attributes('aria-controls')).toBe('media-hub-panel-generate')
    expect(wrapper.find('#media-hub-panel-generate').exists()).toBe(true)
    expect(wrapper.find('#media-hub-panel-generate').attributes('role')).toBe('tabpanel')
    expect(wrapper.find('#media-hub-panel-generate').attributes('aria-labelledby')).toBe(
      'media-hub-tab-generate',
    )

    expect(wrapper.find('[data-testid="audio-workspace-stub"]').exists()).toBe(false)
    expect(wrapper.find('.media-workspace').exists()).toBe(true)
    expect(wrapper.get('.media-workspace .page-header h2').text()).toBe('Generate')
    expect(wrapper.find('.media-workspace h1').exists()).toBe(false)
    expect(wrapper.find('[data-testid="media-gallery"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="presets-refresh"]').exists()).toBe(true)
    expect(replace).not.toHaveBeenCalled()
    expect(fetchAudioResults).not.toHaveBeenCalled()
  })

  it('falls back to Generate for an unknown view query', async () => {
    route.query = { view: 'not-a-view' }
    const wrapper = await mountReady()

    expect(wrapper.find('.media-workspace').exists()).toBe(true)
    expect(hubTabs(wrapper)[1].attributes('aria-selected')).toBe('true')
    expect(wrapper.find('[data-testid="audio-workspace-stub"]').exists()).toBe(false)
  })

  it('switches Audio, Generate, and Gallery through query-backed tabs and preserves query metadata', async () => {
    route.query = { view: 'generate', model: 'audio/tts', tab: 'tts' }
    const wrapper = await mountReady()
    expect(wrapper.find('.media-workspace').exists()).toBe(true)

    await tabNamed(wrapper, 'Audio').trigger('click')
    await flushPromises()
    expect(replace).toHaveBeenLastCalledWith({
      query: { view: 'audio', model: 'audio/tts', tab: 'tts' },
    })
    expect(route.query.view).toBe('audio')
    const audioStub = wrapper.get('[data-testid="audio-workspace-stub"]')
    expect(audioStub.exists()).toBe(true)
    expect(audioStub.attributes('data-embedded')).toBe('true')
    expect(wrapper.findAll('h1')).toHaveLength(1)
    expect(wrapper.get('h1').text()).toBe('Media')
    expect(hubTabs(wrapper)[0].attributes('aria-selected')).toBe('true')
    expect(hubTabs(wrapper)[0].attributes('aria-controls')).toBe('media-hub-panel-audio')
    expect(wrapper.find('#media-hub-panel-audio').exists()).toBe(true)
    expect(wrapper.find('.media-workspace').exists()).toBe(false)

    await tabNamed(wrapper, 'Gallery').trigger('click')
    await flushPromises()
    expect(replace).toHaveBeenLastCalledWith({
      query: { view: 'gallery', model: 'audio/tts', tab: 'tts' },
    })
    expect(wrapper.find('[data-testid="media-gallery-view"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="audio-workspace-stub"]').exists()).toBe(false)
    expect(wrapper.findAll('h1')).toHaveLength(1)
    expect(wrapper.find('[data-testid="gallery-empty"]').exists()).toBe(true)

    await tabNamed(wrapper, 'Generate').trigger('click')
    await flushPromises()
    expect(replace).toHaveBeenLastCalledWith({
      query: { view: 'generate', model: 'audio/tts', tab: 'tts' },
    })
    expect(wrapper.find('.media-workspace').exists()).toBe(true)
    expect(wrapper.find('[data-testid="media-gallery-view"]').exists()).toBe(false)
  })

  it('supports keyboard roving selection on the Media sections tablist', async () => {
    const wrapper = await mountReady()
    const tabs = hubTabs(wrapper)
    expect(tabs[1].attributes('tabindex')).toBe('0')
    expect(tabs[0].attributes('tabindex')).toBe('-1')

    await tabs[1].trigger('keydown', { key: 'ArrowRight' })
    await flushPromises()

    expect(replace).toHaveBeenCalledWith({ query: { view: 'gallery' } })
    expect(route.query.view).toBe('gallery')
    expect(hubTabs(wrapper)[2].attributes('aria-selected')).toBe('true')
    expect(hubTabs(wrapper)[2].attributes('tabindex')).toBe('0')
    expect(wrapper.find('[data-testid="media-gallery-view"]').exists()).toBe(true)
  })

  it('uploads each completed audio clip with its request metadata and updates the audio store', async () => {
    route.query = { view: 'audio' }
    uploadAudioResult.mockImplementation(async (payload) => savedAudioResult(payload))
    const wrapper = await mountReady()

    const stub = wrapper.findComponent(AudioWorkspaceStub)
    expect(stub.props('embedded')).toBe(true)
    const result = audioResultEvent()
    stub.vm.$emit('result', result)
    await flushPromises()

    expect(uploadAudioResult).toHaveBeenCalledTimes(1)
    const uploaded = uploadAudioResult.mock.calls[0][0]
    expect(uploaded).toMatchObject({
      filename: 'audio.wav',
      label: 'Speech',
      model_id: 'audio/tts',
      model_label: 'TTS Demo',
      task: 'tts',
      task_label: 'Speech',
      prompt: 'Hello there',
      input: { text: 'Hello there' },
      sample_rate: 24000,
      channels: 1,
    })
    expect(uploaded.blob).toBeInstanceOf(Blob)

    const store = useAudioGalleryStore()
    expect(store.items.map((item) => item.id)).toEqual(['saved-audio.wav'])
    expect(store.total).toBe(1)
    expect(wrapper.get('[data-testid="hub-audio-count"]').text()).toBe('1 audio result')
    expect(toastEntry('Audio result saved to Gallery')?.severity).toBe('success')
    expect(wrapper.find('[data-testid="audio-workspace-stub"]').exists()).toBe(true)

    // Re-emitting the same run payload must not save duplicate clips.
    stub.vm.$emit('result', result)
    await flushPromises()
    expect(uploadAudioResult).toHaveBeenCalledTimes(1)
    expect(store.items).toHaveLength(1)
  })

  it('warns without blocking when an audio upload fails and keeps saving subsequent tasks', async () => {
    route.query = { view: 'audio' }
    uploadAudioResult.mockRejectedValueOnce({
      response: { data: { detail: 'Storage unavailable' } },
    })
    const wrapper = await mountReady()
    const stub = wrapper.findComponent(AudioWorkspaceStub)

    stub.vm.$emit('result', audioResultEvent())
    await flushPromises()

    const warning = toastEntry('Audio result not saved to Gallery')
    expect(warning?.severity).toBe('warn')
    expect(warning?.detail).toContain('Storage unavailable')
    expect(toastEntry('Audio result saved to Gallery')).toBeUndefined()
    expect(useAudioGalleryStore().items).toEqual([])
    expect(wrapper.find('[data-testid="audio-workspace-stub"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="hub-audio-count"]').exists()).toBe(false)

    uploadAudioResult.mockImplementationOnce(async (payload) =>
      savedAudioResult(payload, { id: 'audio-saved-second', label: 'Second take' }),
    )
    stub.vm.$emit(
      'result',
      audioResultEvent({
        clips: [
          {
            blob: new Blob(['second-wav'], { type: 'audio/wav' }),
            filename: 'second.wav',
            label: 'Second take',
            sample_rate: 24000,
            channels: 1,
          },
        ],
        input: { prompt: 'Second prompt' },
      }),
    )
    await flushPromises()

    expect(uploadAudioResult).toHaveBeenCalledTimes(2)
    const store = useAudioGalleryStore()
    expect(store.items.map((item) => item.id)).toEqual(['audio-saved-second'])
    expect(uploadAudioResult.mock.calls[1][0].prompt).toBe('Second prompt')
    expect(wrapper.get('[data-testid="hub-audio-count"]').text()).toBe('1 audio result')
    expect(toastEntry('Audio result saved to Gallery')?.severity).toBe('success')
  })

  it('uploads one gallery item per clip for multi-output audio tasks', async () => {
    route.query = { view: 'audio' }
    uploadAudioResult.mockImplementation(async (payload) =>
      savedAudioResult(payload, { id: `saved-${payload.filename}` }),
    )
    const wrapper = await mountReady()
    const stub = wrapper.findComponent(AudioWorkspaceStub)

    stub.vm.$emit(
      'result',
      audioResultEvent({
        clips: [
          {
            blob: new Blob(['drums'], { type: 'audio/wav' }),
            filename: 'drums.wav',
            label: 'drums',
            sample_rate: 44100,
            channels: 2,
          },
          {
            blob: new Blob(['vocals'], { type: 'audio/wav' }),
            filename: 'vocals.wav',
            label: 'vocals',
            sample_rate: 44100,
            channels: 2,
          },
        ],
        model_id: 'audio/sep',
        model_label: 'Demucs',
        task: 'sep',
        task_label: 'Separate',
        input: { audio: '/data/mix.wav' },
      }),
    )
    await flushPromises()

    expect(uploadAudioResult).toHaveBeenCalledTimes(2)
    const uploaded = uploadAudioResult.mock.calls.map(([payload]) => payload)
    expect(uploaded.map((payload) => payload.filename)).toEqual(['drums.wav', 'vocals.wav'])
    expect(uploaded.map((payload) => payload.label)).toEqual(['drums', 'vocals'])
    expect(uploaded.map((payload) => payload.task_label)).toEqual(['Separate', 'Separate'])
    expect(uploaded.every((payload) => payload.prompt === null)).toBe(true)
    expect(useAudioGalleryStore().items).toHaveLength(2)
    expect(wrapper.get('[data-testid="hub-audio-count"]').text()).toBe('2 audio results')
  })

  it('gallery Reuse Params switches to Generate and hydrates the real composer', async () => {
    route.query = { view: 'gallery' }
    completedPage = { items: [visualJob()], total: 1, limit: 50, offset: 0 }
    const wrapper = await mountReady()

    expect(wrapper.get('[data-testid="hub-visual-count"]').text()).toBe('1 visual job')
    expect(wrapper.find('[data-testid="gallery-unified-grid"]').exists()).toBe(true)
    expect(wrapper.find('[data-job-id="job-video-0001"]').exists()).toBe(true)
    expect(wrapper.find('[data-gallery-kind="visual"]').exists()).toBe(true)
    expect(wrapper.find('.media-workspace').exists()).toBe(false)

    await wrapper.get('[data-testid="gallery-reuse"]').trigger('click')
    await flushPromises()
    await nextTick()
    await flushPromises()

    expect(replace).toHaveBeenLastCalledWith({ query: { view: 'generate' } })
    expect(route.query.view).toBe('generate')
    expect(wrapper.find('[data-testid="gallery-reuse"]').exists()).toBe(false)
    expect(wrapper.find('.media-workspace').exists()).toBe(true)
    expect(wrapper.get('.media-workspace .page-header h2').text()).toBe('Generate')
    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-dual')
    expect(wrapper.get('#media-prompt').element.value).toBe('Restored harbor at dusk')
    expect(wrapper.get('#media-param-aspect_ratio').element.value).toBe('tall')
    expect(wrapper.get('#media-param-duration').element.value).toBe('7')
    expect(wrapper.get('#media-param-steps').element.value).toBe('15')
    expect(wrapper.get('#media-param-flag').element.checked).toBe(true)
    expect(wrapper.get('#media-param-seed').element.value).toBe('keep-me')
    expect(wrapper.get('[data-testid="advanced-settings"]').element.open).toBe(true)
    expect(wrapper.get('[data-testid="composer-notice"]').text()).toContain(
      'Loaded Video Preset settings from completed job job-vide.',
    )
    expect(
      wrapper.findAll('[data-asset-id]').map((chip) => chip.attributes('data-asset-id')),
    ).toEqual(['asset-ref-a', 'asset-ref-b'])
    expect(wrapper.findComponent(MediaWorkspace).props('pendingReuse')).toBeNull()
    expect(wrapper.findAll('h1')).toHaveLength(1)
    expect(wrapper.get('h1').text()).toBe('Media')
  })

  it('gallery Open audio switches to Audio with the stored model and task query', async () => {
    route.query = { view: 'gallery', source: 'gallery' }
    audioPage = {
      items: [audioResult({ model_id: 'audio/tts', task: 'tts' })],
      total: 1,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    expect(wrapper.get('[data-testid="hub-audio-count"]').text()).toBe('1 audio result')
    await wrapper.get('[data-testid="audio-gallery-open"]').trigger('click')
    await flushPromises()

    expect(replace).toHaveBeenLastCalledWith({
      query: { view: 'audio', source: 'gallery', model: 'audio/tts', tab: 'tts' },
    })
    expect(route.query).toMatchObject({ view: 'audio', model: 'audio/tts', tab: 'tts' })
    const stub = wrapper.get('[data-testid="audio-workspace-stub"]')
    expect(stub.attributes('data-embedded')).toBe('true')
    expect(wrapper.find('[data-testid="media-gallery-view"]').exists()).toBe(false)
    expect(wrapper.findAll('h1')).toHaveLength(1)
    expect(wrapper.get('h1').text()).toBe('Media')
    expect(hubTabs(wrapper)[0].attributes('aria-selected')).toBe('true')
  })
})
