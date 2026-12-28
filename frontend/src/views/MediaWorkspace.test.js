import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import { createPinia, setActivePinia } from 'pinia'

const toastAdd = vi.fn()
const confirmRequire = vi.fn()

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
  }
})

import * as mediaApi from '@/api/media'
import MediaWorkspace from './MediaWorkspace.vue'

enableAutoUnmount(afterEach)

const {
  fetchMediaPresets,
  uploadMediaAsset,
  createMediaJob,
  fetchMediaJobs,
  fetchMediaJob,
  cancelMediaJob,
  deleteMediaJob,
} = mediaApi

// ---------------------------------------------------------------------------
// Generic API fixtures. Bounds, choices, labels, stages, and limits are
// deliberately fixture data (and differ from any real engine) so tests prove
// the workspace renders whatever the API sends rather than hardcoded values.
// ---------------------------------------------------------------------------

const FIXED_NOW = '2026-01-01T12:00:00.000Z'

const DEFAULT_VIDEO_PARAMS = {
  aspect_ratio: 'wide',
  megapixels: 0.6,
  duration: 4,
  steps: 10,
  sol_vae: false,
  seed: 'auto',
}

function videoParams(overrides = {}) {
  return {
    prompt: 'A calm lake at sunrise',
    ref_asset_ids: [],
    ...DEFAULT_VIDEO_PARAMS,
    ...overrides,
  }
}

function makeVideoPreset(overrides = {}) {
  return {
    id: 'preset-video',
    label: 'Video Preset',
    description: 'Short test clips from the video engine.',
    kind: 'video',
    kind_label: 'Video',
    engine_id: 'engine-a',
    engine_label: 'Engine A',
    subcommand: ['video'],
    defaults: { steps: 10, sol_vae: false },
    params: [
      {
        key: 'aspect_ratio',
        label: 'Aspect ratio',
        type: 'enum',
        choices: ['wide', 'tall', 'square'],
        default: 'wide',
        description: 'Output frame shape.',
      },
      {
        key: 'megapixels',
        label: 'Megapixels',
        type: 'number',
        min: 0.4,
        max: 1.2,
        step: 0.1,
        default: 0.6,
      },
      {
        key: 'duration',
        label: 'Duration',
        type: 'integer',
        min: 2,
        max: 9,
        step: 1,
        default: 4,
        description: 'Clip length.',
      },
      {
        key: 'steps',
        label: 'Steps',
        type: 'integer',
        min: 2,
        max: 20,
        step: 1,
        default: 6,
      },
      {
        key: 'sol_vae',
        label: 'Sol VAE decoder',
        type: 'boolean',
        default: true,
      },
      {
        key: 'seed',
        label: 'Seed',
        type: 'string',
        default: 'auto',
        placeholder: 'auto',
      },
    ],
    allowed_gpu_profiles: ['gpu-quad', 'gpu-dual'],
    max_reference_images: 2,
    prompt: {
      label: 'Prompt',
      required: true,
      max_length: 60,
      placeholder: 'Describe the clip',
    },
    output: {
      mode: 'file',
      artifact: 'output.mp4',
      mime_type: 'video/mp4',
      media_kind: 'video',
    },
    stages: [
      { id: 'loading', label: 'Loading model' },
      { id: 'denoise', label: 'Denoising' },
      { id: 'postprocessing', label: 'Verifying output' },
    ],
    ...overrides,
  }
}

function makeAltVideoPreset(overrides = {}) {
  return makeVideoPreset({
    id: 'preset-video-alt',
    label: 'Video Preset Alt',
    description: 'Alternate preset with its own defaults and GPU allowance.',
    defaults: { steps: 14, aspect_ratio: 'tall' },
    allowed_gpu_profiles: ['gpu-dual'],
    ...overrides,
  })
}

function makeImagePreset(overrides = {}) {
  return {
    id: 'preset-image',
    label: 'Image Preset',
    description: 'Still images from the image engine.',
    kind: 'image',
    kind_label: 'Image',
    engine_id: 'engine-b',
    engine_label: 'Engine B',
    subcommand: ['image'],
    defaults: {},
    params: [
      {
        key: 'size',
        label: 'Size',
        type: 'enum',
        choices: ['small', 'medium', 'large'],
        default: 'medium',
      },
      {
        key: 'seed',
        label: 'Seed',
        type: 'integer',
        min: 0,
        max: 9999,
        step: 1,
        default: 42,
      },
      {
        key: 'literal_prompt',
        label: 'Literal prompt',
        type: 'boolean',
        default: false,
      },
    ],
    allowed_gpu_profiles: ['gpu-image'],
    max_reference_images: 0,
    prompt: {
      label: 'Description',
      required: true,
      max_length: 80,
      placeholder: 'Describe the image',
    },
    output: {
      mode: 'directory',
      artifact: 'output.png',
      mime_type: 'image/png',
      media_kind: 'image',
    },
    stages: [
      { id: 'loading', label: 'Loading model' },
      { id: 'sampling', label: 'Rendering image' },
    ],
    ...overrides,
  }
}

function makeGpuProfiles(overrides = {}) {
  return [
    {
      id: 'gpu-quad',
      label: '4× Test GPU TP4',
      engine_id: 'engine-a',
      devices: [0, 1, 2, 3],
      flags: [],
      safety_floor_mib: 1024,
      evicts: [],
      leased: false,
      ...overrides.quad,
    },
    {
      id: 'gpu-dual',
      label: '2× Test GPU TP2',
      engine_id: 'engine-a',
      devices: [0, 1],
      flags: ['--profile-flag'],
      safety_floor_mib: 512,
      evicts: ['resident-model'],
      leased: false,
      ...overrides.dual,
    },
    {
      id: 'gpu-image',
      label: '1× Test GPU',
      engine_id: 'engine-b',
      devices: [0],
      flags: [],
      safety_floor_mib: 512,
      evicts: [],
      leased: false,
      ...overrides.image,
    },
  ]
}

function makeCapabilities(overrides = {}) {
  return [
    {
      engine_id: 'engine-a',
      engine_label: 'Engine A',
      ready: true,
      probed_at: FIXED_NOW,
      checks: [
        { id: 'binary', label: 'Binary probe', status: 'ok', detail: 'binary found' },
        { id: 'flags', label: 'Flag scan', status: 'ok', detail: 'all flags present' },
      ],
      ...overrides.engineA,
    },
    {
      engine_id: 'engine-b',
      engine_label: 'Engine B',
      ready: true,
      probed_at: FIXED_NOW,
      checks: [{ id: 'binary', label: 'Binary probe', status: 'ok', detail: 'binary found' }],
      ...overrides.engineB,
    },
  ]
}

function readyPresets(overrides = {}) {
  return {
    ready: true,
    capabilities: makeCapabilities(),
    presets: [makeVideoPreset(), makeAltVideoPreset(), makeImagePreset()],
    gpu_profiles: makeGpuProfiles(),
    ...overrides,
  }
}

function jobWithId(id, overrides = {}) {
  const params = overrides.params ?? videoParams()
  const progress = overrides.progress ?? {
    stage: 'denoise',
    step: 2,
    total_steps: 8,
    elapsed_s: 1.2,
    message: null,
  }
  return {
    id,
    kind: 'video',
    status: 'running',
    preset_id: 'preset-video',
    engine_id: 'engine-a',
    gpu_profile: 'gpu-quad',
    gpu_profile_label: '4× Test GPU TP4',
    params,
    params_json: JSON.stringify(params),
    progress,
    progress_json: null,
    media_meta: null,
    media_meta_json: null,
    artifact_path: null,
    artifact_url: null,
    error: null,
    created_at: FIXED_NOW,
    started_at: FIXED_NOW,
    finished_at: null,
    pid: 100,
    pgid: 100,
    events_url: `/api/media/jobs/${id}/events`,
    ...overrides,
  }
}

function completedVideoJob(overrides = {}) {
  const params = videoParams({ prompt: 'Ocean waves at dusk' })
  return jobWithId('a1b2c3d4e5f6', {
    status: 'completed',
    params,
    params_json: JSON.stringify(params),
    progress: { stage: '', step: null, total_steps: null, elapsed_s: 18.2, message: null },
    artifact_path: 'jobs/a1b2c3d4e5f6/output.mp4',
    artifact_url: '/api/media/artifacts/a1b2c3d4e5f6',
    media_meta: { duration: 5.17, audio_sample_rate: 32000 },
    started_at: '2026-01-01T12:00:00.000Z',
    finished_at: '2026-01-01T12:00:18.200Z',
    ...overrides,
  })
}

function completedImageJob(overrides = {}) {
  const params = {
    prompt: 'Mountain sunrise through mist',
    ref_asset_ids: ['asset-ref-a', 'asset-ref-b'],
    size: 'medium',
    seed: 777,
    literal_prompt: true,
  }
  return jobWithId('b2c3d4e5f6a1', {
    kind: 'image',
    status: 'completed',
    preset_id: 'preset-image',
    engine_id: 'engine-b',
    gpu_profile: 'gpu-image',
    gpu_profile_label: '1× Test GPU',
    params,
    params_json: JSON.stringify(params),
    progress: { stage: '', step: null, total_steps: null, elapsed_s: 7.4, message: null },
    artifact_path: 'jobs/b2c3d4e5f6a1/output.png',
    artifact_url: '/api/media/artifacts/b2c3d4e5f6a1',
    media_meta: { width: 1024, height: 768 },
    started_at: '2026-01-01T12:05:00.000Z',
    finished_at: '2026-01-01T12:05:07.400Z',
    ...overrides,
  })
}

// ---------------------------------------------------------------------------
// Controllable native EventSource replacement.
// ---------------------------------------------------------------------------

class FakeEventSource {
  static instances = []

  static reset() {
    FakeEventSource.instances = []
  }

  constructor(url, options) {
    this.url = url
    this.options = options
    this.closed = false
    this.listeners = new Map()
    this.onopen = null
    this.onerror = null
    this.onmessage = null
    FakeEventSource.instances.push(this)
  }

  addEventListener(type, listener) {
    const list = this.listeners.get(type) || []
    list.push(listener)
    this.listeners.set(type, list)
  }

  removeEventListener(type, listener) {
    const list = this.listeners.get(type) || []
    this.listeners.set(
      type,
      list.filter((item) => item !== listener),
    )
  }

  close() {
    this.closed = true
  }

  emit(type, payload) {
    if (type === 'open') {
      this.onopen?.({ type: 'open' })
      return
    }
    if (type === 'error') {
      this.onerror?.({ type: 'error' })
      return
    }
    const event = {
      type,
      data: typeof payload === 'string' ? payload : JSON.stringify(payload),
    }
    for (const listener of this.listeners.get(type) || []) listener(event)
    if (type === 'message') this.onmessage?.(event)
  }
}

function latestEventSource() {
  return FakeEventSource.instances[FakeEventSource.instances.length - 1]
}

// ---------------------------------------------------------------------------
// PrimeVue stubs that render real native controls for accessible assertions.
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

const mountStubs = {
  Button: ButtonStub,
  Tag: TagStub,
  Select: SelectStub,
  InputNumber: InputNumberStub,
  InputText: InputTextStub,
  ToggleSwitch: ToggleSwitchStub,
  LoadingState: LoadingStateStub,
}

function mountWorkspace({ props = {} } = {}) {
  return mount(MediaWorkspace, {
    attachTo: document.body,
    props,
    global: { stubs: mountStubs },
  })
}

async function mountReady({ props = {} } = {}) {
  const wrapper = mountWorkspace({ props })
  await flushPromises()
  return wrapper
}

async function selectTab(wrapper, label) {
  const tab = wrapper.findAll('[role="tab"]').find((node) => node.text().trim() === label)
  expect(tab, `tab ${label}`).toBeTruthy()
  await tab.trigger('click')
  await flushPromises()
}

async function fillPrompt(wrapper, value = 'A calm lake at sunrise') {
  await wrapper.get('#media-prompt').setValue(value)
  await flushPromises()
}

function setFiles(input, files) {
  Object.defineProperty(input.element, 'files', {
    value: files,
    configurable: true,
  })
}

function makeImageFile(name, type = 'image/png') {
  return new File(['image-bytes'], name, { type })
}

function assetFor(file) {
  const stem = String(file?.name || 'image').replace(/\.[^.]+$/, '')
  const id = `asset-${stem}`
  return {
    asset_id: id,
    url: `/api/media/assets/${id}`,
    sha256: 'a'.repeat(64),
    mime_type: file?.type || 'image/png',
    size: 11,
    filename: file?.name || `${stem}.png`,
  }
}

function toastSummaries() {
  return toastAdd.mock.calls.map(([entry]) => entry.summary)
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

// ---------------------------------------------------------------------------
// Shared per-test state.
// ---------------------------------------------------------------------------

let completedPage
let activePage
let completedHandler
let activeHandler
let currentPresets

function defaultFetchJobs(query = {}) {
  if (query && query.status === 'completed') {
    return typeof completedHandler === 'function' ? completedHandler(query) : completedPage
  }
  return typeof activeHandler === 'function' ? activeHandler(query) : activePage
}

beforeEach(() => {
  setActivePinia(createPinia())
  toastAdd.mockReset()
  confirmRequire.mockReset()
  FakeEventSource.reset()
  vi.stubGlobal('EventSource', FakeEventSource)
  completedPage = { items: [], total: 0, limit: 50, offset: 0 }
  activePage = { items: [], total: 0, limit: 20, offset: 0 }
  completedHandler = null
  activeHandler = null
  currentPresets = readyPresets()

  fetchMediaPresets.mockReset().mockImplementation(async () => currentPresets)
  uploadMediaAsset.mockReset().mockImplementation(async (file) => assetFor(file))
  createMediaJob.mockReset()
  fetchMediaJobs.mockReset().mockImplementation(async (query = {}) => defaultFetchJobs(query))
  fetchMediaJob.mockReset()
  cancelMediaJob.mockReset()
  deleteMediaJob.mockReset().mockResolvedValue(undefined)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('MediaWorkspace', () => {
  it('renders presets, kinds, GPU profiles, and the prompt gate from the API payload', async () => {
    const wrapper = await mountReady()

    expect(wrapper.get('h1').text()).toBe('Media')
    expect(wrapper.findAll('[role="tab"]').map((tab) => tab.text())).toEqual(['Video', 'Image'])
    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    const presetLabels = wrapper
      .get('#media-preset')
      .findAll('option')
      .map((option) => option.text())
    expect(presetLabels).toEqual(['Video Preset', 'Video Preset Alt'])

    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-quad')
    expect(
      wrapper
        .get('#media-gpu-profile')
        .findAll('option')
        .map((option) => option.text()),
    ).toEqual(['4× Test GPU TP4', '2× Test GPU TP2'])
    expect(wrapper.get('[data-testid="gpu-eviction-badge"]').text()).toBe('GPUs available')
    expect(wrapper.get('[data-testid="gpu-eviction-detail"]').text()).toContain(
      'No loaded models will be evicted.',
    )
    expect(wrapper.get('#media-preset-hint').text()).toContain('Runs on Engine A.')

    // Prompt label, placeholder, and limit all come from the payload.
    expect(wrapper.get('label[for="media-prompt"]').text()).toContain('Prompt')
    expect(wrapper.get('#media-prompt').attributes('placeholder')).toBe('Describe the clip')
    expect(wrapper.get('#media-prompt').attributes('maxlength')).toBe('60')
    expect(wrapper.get('#media-prompt-count').text()).toBe('0 / 60')

    // Advanced fields render generically from preset.params.
    expect(wrapper.get('label[for="media-param-aspect_ratio"]').text()).toContain('Aspect ratio')
    expect(wrapper.get('label[for="media-param-megapixels"]').text()).toContain('Megapixels')
    expect(wrapper.get('label[for="media-param-duration"]').text()).toContain('Duration')
    expect(wrapper.get('label[for="media-param-steps"]').text()).toContain('Steps')
    expect(wrapper.get('label[for="media-param-sol_vae"]').text()).toContain('Sol VAE decoder')
    expect(wrapper.get('label[for="media-param-seed"]').text()).toContain('Seed')

    const duration = wrapper.get('#media-param-duration')
    expect(duration.attributes('min')).toBe('2')
    expect(duration.attributes('max')).toBe('9')
    expect(duration.attributes('step')).toBe('1')
    const megapixels = wrapper.get('#media-param-megapixels')
    expect(megapixels.attributes('min')).toBe('0.4')
    expect(megapixels.attributes('max')).toBe('1.2')
    expect(megapixels.attributes('step')).toBe('0.1')
    expect(
      wrapper
        .get('#media-param-aspect_ratio')
        .findAll('option')
        .map((o) => o.text()),
    ).toEqual(['wide', 'tall', 'square'])
    expect(wrapper.get('#media-param-aspect_ratio').element.value).toBe('wide')
    expect(wrapper.get('#media-param-duration').element.value).toBe('4')
    expect(wrapper.get('#media-param-steps').element.value).toBe('10')
    expect(wrapper.get('#media-param-sol_vae').element.checked).toBe(false)
    expect(wrapper.get('#media-param-seed').element.value).toBe('auto')
    expect(wrapper.get('#media-param-duration').attributes('aria-describedby')).toContain(
      'media-param-duration-hint',
    )
    expect(wrapper.text()).toContain('Range 2–9 · Step 1')
    expect(wrapper.text()).toContain('Clip length.')

    // Ready + empty prompt: submission is gated.
    const submit = wrapper.get('[data-testid="media-submit"]')
    expect(submit.element.disabled).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Enter a prompt to start a job.',
    )
    expect(wrapper.find('[data-testid="capability-banner"]').exists()).toBe(false)
    expect(FakeEventSource.instances).toHaveLength(0)
    expect(wrapper.text()).toContain('No active run')
    expect(wrapper.text()).toContain('No finished media yet')

    await fillPrompt(wrapper, 'A calm lake')
    expect(wrapper.get('#media-prompt-count').text()).toBe('11 / 60')
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(false)
    expect(wrapper.find('[data-testid="submit-blocked-hint"]').exists()).toBe(false)
  })

  it('switches kinds and presets, applying manifest defaults and preset GPU allowances', async () => {
    const wrapper = await mountReady()

    await selectTab(wrapper, 'Image')
    expect(wrapper.get('[data-testid="selected-kind-tag"]').text()).toBe('Image')
    expect(wrapper.get('#media-preset').element.value).toBe('preset-image')
    expect(
      wrapper
        .get('#media-gpu-profile')
        .findAll('option')
        .map((option) => option.text()),
    ).toEqual(['1× Test GPU'])
    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-image')
    expect(wrapper.find('[data-testid="reference-dropzone"]').exists()).toBe(false)
    expect(wrapper.get('label[for="media-prompt"]').text()).toContain('Description')
    expect(wrapper.get('#media-prompt-count').text()).toBe('0 / 80')
    expect(wrapper.get('#media-param-size').element.value).toBe('medium')
    expect(wrapper.get('#media-param-seed').element.value).toBe('42')
    expect(wrapper.get('#media-param-literal_prompt').element.checked).toBe(false)

    await selectTab(wrapper, 'Video')
    await wrapper.get('#media-preset').setValue('preset-video-alt')
    await flushPromises()

    expect(wrapper.get('#media-preset').element.value).toBe('preset-video-alt')
    expect(wrapper.get('#media-param-steps').element.value).toBe('14')
    expect(wrapper.get('#media-param-aspect_ratio').element.value).toBe('tall')
    // The alternate preset does not override sol_vae, so the kind spec default wins.
    expect(wrapper.get('#media-param-sol_vae').element.checked).toBe(true)
    expect(
      wrapper
        .get('#media-gpu-profile')
        .findAll('option')
        .map((option) => option.text()),
    ).toEqual(['2× Test GPU TP2'])
    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-dual')
    expect(wrapper.get('[data-testid="gpu-eviction-badge"]').text()).toBe('Evicts 1 loaded model')
    expect(wrapper.get('[data-testid="gpu-eviction-detail"]').text()).toContain(
      'Starting this job evicts: resident-model.',
    )
    expect(wrapper.find('[data-testid="reference-dropzone"]').exists()).toBe(true)

    // Returning to the first preset resets its own defaults.
    await wrapper.get('#media-preset').setValue('preset-video')
    await flushPromises()
    expect(wrapper.get('#media-param-steps').element.value).toBe('10')
    expect(wrapper.get('#media-param-aspect_ratio').element.value).toBe('wide')
    expect(wrapper.get('#media-param-sol_vae').element.checked).toBe(false)
    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-quad')
  })

  it('shows a live leased/eviction badge from the selected profile', async () => {
    currentPresets = readyPresets({
      gpu_profiles: makeGpuProfiles({
        quad: { evicts: ['resident-model'], leased: true },
      }),
    })
    const wrapper = await mountReady()
    expect(wrapper.get('[data-testid="gpu-eviction-badge"]').text()).toBe('GPUs leased · evicts 1')
    expect(wrapper.get('[data-testid="gpu-eviction-detail"]').text()).toContain(
      'Another run holds these GPUs.',
    )
    expect(wrapper.get('[data-testid="gpu-eviction-badge"]').attributes('title')).toContain(
      'resident-model',
    )
  })

  it('validates prompt length and advanced manifest bounds before submitting', async () => {
    const wrapper = await mountReady()

    await wrapper.get('#media-prompt').setValue('x'.repeat(61))
    await flushPromises()
    expect(wrapper.get('#media-prompt-count').text()).toBe('61 / 60')
    expect(wrapper.get('#media-prompt-error').text()).toContain(
      'Prompt must be 60 characters or fewer.',
    )
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Prompt must be 60 characters or fewer.',
    )

    await fillPrompt(wrapper, 'ok')
    expect(wrapper.find('#media-prompt-error').exists()).toBe(false)
    expect(wrapper.find('[data-testid="submit-blocked-hint"]').exists()).toBe(false)
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(false)

    // A manifest-bound violation surfaces its own message and blocks submit.
    const duration = wrapper.get('#media-param-duration')
    await duration.setValue('25')
    await flushPromises()
    expect(wrapper.get('#media-param-duration-error').text()).toBe('Enter a value between 2 and 9.')
    expect(wrapper.get('[data-testid="advanced-settings"]').element.open).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Fix 1 advanced setting before starting a job.',
    )
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)

    await wrapper.get('#media-param-duration').setValue('4.5')
    await flushPromises()
    expect(wrapper.get('#media-param-duration-error').text()).toBe('Enter a whole number.')

    await wrapper.get('#media-param-duration').setValue('5')
    await wrapper.get('#media-param-megapixels').setValue('1.3')
    await flushPromises()
    expect(wrapper.get('#media-param-megapixels-error').text()).toBe(
      'Enter a value between 0.4 and 1.2.',
    )
    await wrapper.get('#media-param-megapixels').setValue('0.8')
    await flushPromises()
    expect(wrapper.find('#media-param-megapixels-error').exists()).toBe(false)
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(false)

    await wrapper.get('#media-param-aspect_ratio').setValue('tall')
    await wrapper.get('#media-param-steps').setValue('12')
    await wrapper.get('#media-param-sol_vae').setValue(true)
    await wrapper.get('#media-param-seed').setValue('fixed-seed')
    await flushPromises()

    let payload
    createMediaJob.mockImplementation(async (body) => {
      payload = body
      return jobWithId('c3d4e5f6a1b2', {
        status: 'queued',
        preset_id: body.preset_id,
        gpu_profile: body.gpu_profile,
        params: { ...body.params, prompt: body.prompt, ref_asset_ids: body.ref_asset_ids },
        progress: { stage: '', step: null, total_steps: null, elapsed_s: 0, message: null },
      })
    })

    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()

    expect(createMediaJob).toHaveBeenCalledWith({
      preset_id: 'preset-video',
      gpu_profile: 'gpu-quad',
      prompt: 'ok',
      ref_asset_ids: [],
      params: {
        aspect_ratio: 'tall',
        megapixels: 0.8,
        duration: 5,
        steps: 12,
        sol_vae: true,
        seed: 'fixed-seed',
      },
    })
    expect(payload).toEqual(createMediaJob.mock.calls[0][0])
  })

  it('uploads reference images, inserts tokens at the cursor, reorders, and removes them', async () => {
    const wrapper = await mountReady()
    const fileOne = makeImageFile('one.png', 'image/png')
    const fileTwo = makeImageFile('two.webp', 'image/webp')
    const input = wrapper.get('input[type="file"]')
    expect(input.attributes('accept')).toContain('image/png')
    expect(input.attributes('accept')).toContain('image/jpeg')
    expect(input.attributes('accept')).toContain('image/webp')

    setFiles(input, [fileOne, fileTwo])
    await input.trigger('change')
    await flushPromises()

    expect(uploadMediaAsset).toHaveBeenCalledTimes(2)
    expect(uploadMediaAsset).toHaveBeenNthCalledWith(1, fileOne)
    expect(uploadMediaAsset).toHaveBeenNthCalledWith(2, fileTwo)
    const chips = () => wrapper.findAll('[data-asset-id]')
    expect(chips().map((chip) => chip.attributes('data-asset-id'))).toEqual([
      'asset-one',
      'asset-two',
    ])
    expect(wrapper.findAll('.media-ref__label').map((node) => node.text())).toEqual([
      'Picture 1',
      'Picture 2',
    ])
    expect(wrapper.findAll('.media-ref__thumb').map((node) => node.attributes('src'))).toEqual([
      '/api/media/assets/asset-one',
      '/api/media/assets/asset-two',
    ])
    expect(wrapper.get('#media-references-count').text()).toBe('2 / 2')
    expect(wrapper.get('[data-testid="reference-limit"]').text()).toContain('Reference limit')
    expect(wrapper.text()).toContain('Use <Picture N> to point the prompt at a reference image.')

    // Insertion at the prompt cursor: "AB" with the caret between A and B.
    const promptField = wrapper.get('#media-prompt')
    await promptField.setValue('AB')
    const textarea = promptField.element
    textarea.focus()
    textarea.setSelectionRange(1, 1)
    await wrapper.get('button[aria-label="Picture 1 insert at prompt cursor"]').trigger('click')
    await flushPromises()
    expect(textarea.value).toBe('A<Picture 1>B')
    expect(document.activeElement).toBe(textarea)
    expect(textarea.selectionStart).toBe(1 + '<Picture 1>'.length)

    // Inserting Picture 2 goes at the current caret (now after the first token).
    await wrapper.get('button[aria-label="Picture 2 insert at prompt cursor"]').trigger('click')
    await flushPromises()
    expect(textarea.value).toBe('A<Picture 1><Picture 2>B')

    // Accessible move controls disable at the ends.
    expect(wrapper.get('button[aria-label="Move Picture 1 earlier"]').element.disabled).toBe(true)
    expect(wrapper.get('button[aria-label="Move Picture 2 later"]').element.disabled).toBe(true)
    await wrapper.get('button[aria-label="Move Picture 1 later"]').trigger('click')
    await flushPromises()
    expect(chips().map((chip) => chip.attributes('data-asset-id'))).toEqual([
      'asset-two',
      'asset-one',
    ])
    expect(wrapper.findAll('.media-ref__label').map((node) => node.text())).toEqual([
      'Picture 1',
      'Picture 2',
    ])
    await wrapper.get('button[aria-label="Move Picture 1 later"]').trigger('click')
    await flushPromises()
    expect(chips().map((chip) => chip.attributes('data-asset-id'))).toEqual([
      'asset-one',
      'asset-two',
    ])

    // Drag reordering via native HTML5 drag events.
    await chips()[0].trigger('dragstart')
    await chips()[1].trigger('drop')
    await chips()[1].trigger('dragend')
    await flushPromises()
    expect(chips().map((chip) => chip.attributes('data-asset-id'))).toEqual([
      'asset-two',
      'asset-one',
    ])

    // Removing updates the Picture numbering and frees a slot.
    await wrapper.get('button[aria-label="Remove Picture 1"]').trigger('click')
    await flushPromises()
    expect(chips().map((chip) => chip.attributes('data-asset-id'))).toEqual(['asset-one'])
    expect(wrapper.findAll('.media-ref__label').map((node) => node.text())).toEqual(['Picture 1'])

    // Dragging a file onto the dropzone uploads it through the API.
    const dropped = makeImageFile('drop.jpeg', 'image/jpeg')
    await wrapper.get('[data-testid="reference-dropzone"]').trigger('drop', {
      dataTransfer: { files: [dropped] },
    })
    await flushPromises()
    expect(uploadMediaAsset).toHaveBeenCalledTimes(3)
    expect(uploadMediaAsset).toHaveBeenLastCalledWith(dropped)
    expect(chips().map((chip) => chip.attributes('data-asset-id'))).toEqual([
      'asset-one',
      'asset-drop',
    ])

    await wrapper.get('button[aria-label="Remove Picture 1"]').trigger('click')
    await flushPromises()
    expect(wrapper.findAll('[data-asset-id]')).toHaveLength(1)
    await wrapper.get('button[aria-label="Remove Picture 1"]').trigger('click')
    await flushPromises()
    expect(wrapper.findAll('[data-asset-id]')).toHaveLength(0)
  })

  it('rejects unsupported reference files, enforces the API limit, and reports upload failures', async () => {
    const wrapper = await mountReady()
    const input = wrapper.get('input[type="file"]')

    const unsupported = makeImageFile('notes.pdf', 'application/pdf')
    setFiles(input, [unsupported])
    await input.trigger('change')
    await flushPromises()
    expect(wrapper.text()).toContain('Choose PNG, JPEG, or WebP images.')
    expect(uploadMediaAsset).not.toHaveBeenCalled()

    await wrapper.get('button[aria-label="Dismiss reference image error"]').trigger('click')
    await flushPromises()
    expect(wrapper.text()).not.toContain('Choose PNG, JPEG, or WebP images.')

    // Over-limit selection uploads only the remaining slots and explains why.
    const extra = [makeImageFile('one.png'), makeImageFile('two.png'), makeImageFile('three.png')]
    setFiles(input, extra)
    await input.trigger('change')
    await flushPromises()
    expect(uploadMediaAsset).toHaveBeenCalledTimes(2)
    expect(wrapper.text()).toContain(
      'Only 2 of 3 selected images can be added; this preset allows 2.',
    )
    expect(wrapper.findAll('[data-asset-id]')).toHaveLength(2)
    expect(wrapper.get('[data-testid="reference-dropzone"] button').element.disabled).toBe(true)
    // A dropped file beyond the limit is rejected before uploading.
    await wrapper.get('[data-testid="reference-dropzone"]').trigger('drop', {
      dataTransfer: { files: [makeImageFile('overflow.png')] },
    })
    await flushPromises()
    expect(uploadMediaAsset).toHaveBeenCalledTimes(2)
    expect(wrapper.text()).toContain('This preset allows at most 2 reference images.')

    // A server rejection is shown inline and can be dismissed.
    await wrapper.get('button[aria-label="Remove Picture 2"]').trigger('click')
    await flushPromises()
    expect(wrapper.text()).not.toContain('This preset allows at most 2 reference images.')
    uploadMediaAsset.mockRejectedValueOnce({
      response: { data: { detail: 'Unsupported image content' } },
    })
    setFiles(input, [makeImageFile('four.png')])
    await input.trigger('change')
    await flushPromises()
    expect(wrapper.text()).toContain('Unsupported image content')
    await wrapper.get('button[aria-label="Dismiss reference image error"]').trigger('click')
    await flushPromises()
    expect(wrapper.text()).not.toContain('Unsupported image content')
  })

  it('waits for an in-flight reference upload before enabling submission', async () => {
    const wrapper = await mountReady()
    const pending = deferred()
    uploadMediaAsset.mockReturnValue(pending.promise)
    const file = makeImageFile('slow.png')
    const input = wrapper.get('input[type="file"]')
    setFiles(input, [file])
    await input.trigger('change')
    await fillPrompt(wrapper, 'wait for the upload')
    await flushPromises()

    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Wait for the reference images to finish uploading.',
    )
    expect(wrapper.text()).toContain('Uploading reference images…')

    pending.resolve(assetFor(file))
    await flushPromises()
    expect(wrapper.findAll('[data-asset-id]')).toHaveLength(1)
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(false)
    expect(wrapper.text()).not.toContain('Uploading reference images…')
  })

  it('submits the manifest payload, refreshes presets, and surfaces submission failures', async () => {
    const refreshedPresets = readyPresets({
      gpu_profiles: makeGpuProfiles({
        quad: { evicts: ['resident-model'], leased: true },
      }),
    })
    fetchMediaPresets
      .mockReset()
      .mockResolvedValueOnce(currentPresets)
      .mockResolvedValue(refreshedPresets)
    const wrapper = await mountReady()
    const submit = wrapper.get('[data-testid="media-submit"]')

    createMediaJob.mockRejectedValueOnce({
      response: { data: { detail: 'Capability changed; refresh presets' } },
    })
    await fillPrompt(wrapper, 'A quiet harbor')
    await submit.trigger('click')
    await flushPromises()

    expect(createMediaJob).toHaveBeenCalledTimes(1)
    expect(wrapper.get('[data-testid="submit-error"]').text()).toContain(
      'Capability changed; refresh presets',
    )
    expect(FakeEventSource.instances).toHaveLength(0)
    expect(wrapper.get('#media-prompt').element.value).toBe('A quiet harbor')
    expect(submit.element.disabled).toBe(false)

    await wrapper.get('[data-testid="submit-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="submit-error"]').exists()).toBe(false)

    let payload
    createMediaJob.mockImplementation(async (body) => {
      payload = body
      return jobWithId('c3d4e5f6a1b2', {
        status: 'queued',
        preset_id: body.preset_id,
        gpu_profile: body.gpu_profile,
        params: { ...body.params, prompt: body.prompt, ref_asset_ids: body.ref_asset_ids },
        progress: { stage: '', step: null, total_steps: null, elapsed_s: 0, message: null },
      })
    })

    const presetsCallsBefore = fetchMediaPresets.mock.calls.length
    await submit.trigger('click')
    await flushPromises()

    expect(payload).toEqual({
      preset_id: 'preset-video',
      gpu_profile: 'gpu-quad',
      prompt: 'A quiet harbor',
      ref_asset_ids: [],
      params: DEFAULT_VIDEO_PARAMS,
    })
    // Submitting refreshes presets so eviction/leased badges stay current.
    expect(fetchMediaPresets.mock.calls.length).toBe(presetsCallsBefore + 1)
    expect(fetchMediaPresets.mock.calls.at(-1)[0]).toEqual({ refresh: false })
    expect(toastSummaries()).toContain('Media job submitted')
    // The refreshed lease state updates the composer's live eviction badge.
    expect(wrapper.get('[data-testid="gpu-eviction-badge"]').text()).toBe('GPUs leased · evicts 1')
    expect(wrapper.get('#media-prompt').element.value).toBe('A quiet harbor')
    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')

    expect(wrapper.get('[data-testid="active-job-card"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Queued')
    expect(wrapper.get('[data-testid="cancel-run"]').exists()).toBe(true)
    expect(FakeEventSource.instances).toHaveLength(1)
    expect(latestEventSource().url).toBe('/api/media/jobs/c3d4e5f6a1b2/events')
    expect(latestEventSource().options).toEqual({ withCredentials: true })
  })

  it('streams snapshot, progress, log, status, and done events into the active run', async () => {
    const wrapper = await mountReady()
    const initial = jobWithId('c3d4e5f6a1b2', {
      status: 'queued',
      progress: { stage: '', step: null, total_steps: null, elapsed_s: 0, message: null },
    })
    createMediaJob.mockResolvedValue(initial)
    await fillPrompt(wrapper, 'A calm lake')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()

    const source = latestEventSource()
    expect(source).toBeTruthy()
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Queued')
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Connecting to live updates',
    )

    source.emit('open')
    await flushPromises()
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Live updates connected',
    )

    const running = jobWithId('c3d4e5f6a1b2', {
      status: 'running',
      progress: { stage: 'denoise', step: 2, total_steps: 8, elapsed_s: 2, message: null },
    })
    source.emit('snapshot', {
      job: running,
      progress: running.progress,
      logs: [
        { seq: 1, line: 'booting runner', ts: FIXED_NOW },
        { seq: 2, line: 'denoise step 1/8', ts: FIXED_NOW },
      ],
      done: false,
    })
    await flushPromises()

    // Stage pill uses the preset's manifest stage label.
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Denoising')
    const progress = wrapper.get('[data-testid="run-progress"]')
    expect(progress.element.value).toBe(2)
    expect(progress.element.max).toBe(8)
    expect(wrapper.text()).toContain('Step 2 of 8')
    expect(wrapper.text()).toContain('booting runner')
    expect(wrapper.text()).toContain('denoise step 1/8')
    expect(wrapper.get('[data-testid="run-logs"] summary').text()).toContain('2 lines')
    expect(wrapper.get('[data-testid="elapsed"]').text()).toContain('Elapsed')
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Live updates connected',
    )

    source.emit('progress', {
      stage: 'denoise',
      step: 5,
      total_steps: 8,
      elapsed_s: 4,
      message: null,
    })
    await flushPromises()
    expect(wrapper.get('[data-testid="run-progress"]').element.value).toBe(5)
    expect(wrapper.text()).toContain('Step 5 of 8')

    source.emit('log', { seq: 3, line: 'denoise step 5/8 done', ts: FIXED_NOW })
    await flushPromises()
    expect(wrapper.text()).toContain('denoise step 5/8 done')
    expect(wrapper.get('[data-testid="run-logs"] summary').text()).toContain('3 lines')

    // Lightweight status events are tolerated without closing the stream.
    source.emit('status', { status: 'postprocessing' })
    await flushPromises()
    expect(source.closed).toBe(false)
    expect(wrapper.get('[data-testid="active-job-card"]').exists()).toBe(true)

    // Terminal done: close the stream, update the card, toast, and refresh the gallery.
    const doneParams = videoParams({ prompt: 'A calm lake' })
    const doneJob = jobWithId('c3d4e5f6a1b2', {
      status: 'completed',
      params: doneParams,
      params_json: JSON.stringify(doneParams),
      progress: { stage: '', step: null, total_steps: null, elapsed_s: 10, message: null },
      artifact_path: 'jobs/c3d4e5f6a1b2/output.mp4',
      artifact_url: '/api/media/artifacts/c3d4e5f6a1b2',
      media_meta: { duration: 4.5, audio_sample_rate: 32000 },
      finished_at: '2026-01-01T12:00:10.000Z',
    })
    completedPage = { items: [doneJob], total: 1, limit: 50, offset: 0 }
    const galleryCallsBefore = fetchMediaJobs.mock.calls.filter(
      ([query]) => query?.status === 'completed',
    ).length

    source.emit('done', doneJob)
    await flushPromises()

    expect(source.closed).toBe(true)
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Completed')
    expect(wrapper.find('[data-testid="cancel-run"]').exists()).toBe(false)
    expect(toastSummaries()).toContain('Media job completed')
    const galleryCalls = fetchMediaJobs.mock.calls.filter(
      ([query]) => query?.status === 'completed',
    )
    expect(galleryCalls.length).toBe(galleryCallsBefore + 1)
    expect(galleryCalls.at(-1)[0]).toEqual({ status: 'completed', limit: 50, offset: 0 })
    // The completed run shows an inline result below the log, and the inline
    // gallery keeps its own card: two video elements, one in each place.
    expect(wrapper.findAll('video')).toHaveLength(2)
    expect(wrapper.findAll('.media-card video')).toHaveLength(1)
    const result = wrapper.get('[data-testid="run-result"]')
    expect(result.element.previousElementSibling.dataset.testid).toBe('run-logs')
    expect(result.get('[data-testid="run-result-video"]').attributes('controls')).toBeDefined()
    expect(result.get('[data-testid="run-result-video"]').attributes('src')).toBe(
      '/api/media/artifacts/c3d4e5f6a1b2',
    )
    expect(result.get('[data-testid="run-result-download"]').attributes('href')).toBe(
      '/api/media/artifacts/c3d4e5f6a1b2',
    )
    expect(wrapper.get('.media-card__badges').text()).toBe('4.5s · 32kHz · 4× Test GPU TP4 · 10s')
  })

  it('ticks the elapsed timer once per second while active and freezes it on completion', async () => {
    vi.useFakeTimers()
    const started = Date.now()
    const startedIso = new Date(started).toISOString()
    const active = jobWithId('c3d4e5f6a1b2', {
      status: 'running',
      started_at: startedIso,
      created_at: startedIso,
    })
    createMediaJob.mockResolvedValue(active)

    const wrapper = mountWorkspace()
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.find('#media-prompt').exists()).toBe(true)
    await wrapper.get('#media-prompt').setValue('timer')
    await vi.advanceTimersByTimeAsync(0)
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(0)

    expect(wrapper.get('[data-testid="elapsed"]').text()).toContain('Elapsed 0s')
    await vi.advanceTimersByTimeAsync(3000)
    expect(wrapper.get('[data-testid="elapsed"]').text()).toContain('Elapsed 3s')

    const source = latestEventSource()
    const done = jobWithId('c3d4e5f6a1b2', {
      status: 'completed',
      started_at: startedIso,
      created_at: startedIso,
      finished_at: new Date(started + 5400).toISOString(),
      progress: { stage: '', step: null, total_steps: null, elapsed_s: 5.4, message: null },
    })
    source.emit('done', done)
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.get('[data-testid="elapsed"]').text()).toContain('Elapsed 5s')

    await vi.advanceTimersByTimeAsync(5000)
    expect(wrapper.get('[data-testid="elapsed"]').text()).toContain('Elapsed 5s')
    vi.useRealTimers()
  })

  it('reconnects live updates after an EventSource error and recovers from exhausted retries', async () => {
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'retry me')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()

    const first = latestEventSource()
    first.emit('open')
    await flushPromises()
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Live updates connected',
    )

    vi.useFakeTimers()
    first.emit('error')
    await vi.advanceTimersByTimeAsync(0)
    expect(first.closed).toBe(true)
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Reconnecting live updates',
    )
    await vi.advanceTimersByTimeAsync(1000)
    await vi.advanceTimersByTimeAsync(0)
    expect(FakeEventSource.instances).toHaveLength(2)
    const second = latestEventSource()
    expect(second.url).toBe('/api/media/jobs/c3d4e5f6a1b2/events')
    second.emit('snapshot', {
      job: active,
      progress: active.progress,
      logs: ['resumed output'],
      done: false,
    })
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.text()).toContain('resumed output')
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Live updates connected',
    )

    // Bounded retries: 1s, 2s, 4s, 8s, 8s, then the next error fails.
    let current = second
    for (const delay of [1000, 2000, 4000, 8000, 8000]) {
      current.emit('error')
      await vi.advanceTimersByTimeAsync(delay)
      await vi.advanceTimersByTimeAsync(0)
      current = latestEventSource()
    }
    expect(FakeEventSource.instances).toHaveLength(7)
    current.emit('error')
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.find('[data-testid="connection-error"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="connection-error"]').text()).toContain(
      'Live updates disconnected',
    )
    expect(FakeEventSource.instances).toHaveLength(7)

    fetchMediaJob.mockResolvedValue(active)
    await wrapper.get('[data-testid="connection-error"] button').trigger('click')
    await vi.advanceTimersByTimeAsync(0)
    await vi.advanceTimersByTimeAsync(0)
    expect(fetchMediaJob).toHaveBeenCalledWith('c3d4e5f6a1b2')
    expect(FakeEventSource.instances).toHaveLength(8)
    latestEventSource().emit('snapshot', {
      job: active,
      progress: active.progress,
      logs: ['manual retry worked'],
      done: false,
    })
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.text()).toContain('manual retry worked')
    expect(wrapper.find('[data-testid="connection-error"]').exists()).toBe(false)
    vi.useRealTimers()
  })

  it('restores the newest active job from the job list on mount and reconnects on remount', async () => {
    const active = jobWithId('c3d4e5f6a1b2', {
      status: 'running',
      progress: { stage: 'loading', step: null, total_steps: null, elapsed_s: 0, message: null },
    })
    activePage = {
      items: [completedVideoJob(), active, completedImageJob()],
      total: 3,
      limit: 20,
      offset: 0,
    }
    const wrapper = await mountReady()

    expect(fetchMediaJobs).toHaveBeenCalledWith({ limit: 20 })
    expect(wrapper.get('[data-testid="active-job-card"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Loading model')
    expect(FakeEventSource.instances).toHaveLength(1)
    const source = latestEventSource()
    expect(source.url).toBe('/api/media/jobs/c3d4e5f6a1b2/events')
    expect(source.options).toEqual({ withCredentials: true })
    source.emit('snapshot', {
      job: active,
      progress: active.progress,
      logs: ['replayed log line'],
      done: false,
    })
    await flushPromises()
    expect(wrapper.text()).toContain('replayed log line')

    wrapper.unmount()
    expect(source.closed).toBe(true)

    const secondWrapper = mountWorkspace()
    await flushPromises()
    expect(FakeEventSource.instances).toHaveLength(2)
    expect(latestEventSource().url).toBe('/api/media/jobs/c3d4e5f6a1b2/events')
    latestEventSource().emit('snapshot', {
      job: active,
      progress: active.progress,
      logs: ['second replay'],
      done: false,
    })
    await flushPromises()
    expect(secondWrapper.text()).toContain('second replay')
  })

  it('finishes from a terminal reconnect snapshot and replays the log tail', async () => {
    activePage = {
      items: [jobWithId('c3d4e5f6a1b2', { status: 'running' })],
      total: 1,
      limit: 20,
      offset: 0,
    }
    const finished = completedVideoJob()
    completedPage = { items: [finished], total: 1, limit: 50, offset: 0 }
    const wrapper = await mountReady()
    const source = latestEventSource()

    source.emit('snapshot', {
      job: finished,
      progress: { stage: '', step: null, total_steps: null, elapsed_s: 5, message: null },
      logs: ['final replayed line'],
      done: true,
    })
    await flushPromises()

    expect(source.closed).toBe(true)
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Completed')
    expect(wrapper.text()).toContain('final replayed line')
    expect(toastSummaries()).toContain('Media job completed')
    expect(wrapper.findAll('video')).toHaveLength(2)
    expect(wrapper.get('[data-testid="run-result-video"]').attributes('src')).toBe(
      '/api/media/artifacts/a1b2c3d4e5f6',
    )
  })

  it('cancels through the API, handles a requested cancel, and finishes on final cancel', async () => {
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'cancel me')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()
    const source = latestEventSource()

    cancelMediaJob.mockResolvedValueOnce({ ...active, status: 'running' })
    await wrapper.get('[data-testid="cancel-run"]').trigger('click')
    await flushPromises()
    expect(cancelMediaJob).toHaveBeenCalledWith('c3d4e5f6a1b2')
    expect(toastSummaries()).toContain('Cancellation requested')
    expect(source.closed).toBe(false)
    expect(wrapper.get('[data-testid="cancel-run"]').exists()).toBe(true)

    cancelMediaJob.mockResolvedValueOnce({
      ...active,
      status: 'cancelled',
      finished_at: '2026-01-01T12:00:05.000Z',
    })
    await wrapper.get('[data-testid="cancel-run"]').trigger('click')
    await flushPromises()
    expect(cancelMediaJob).toHaveBeenCalledTimes(2)
    expect(source.closed).toBe(true)
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Cancelled')
    expect(wrapper.find('[data-testid="cancel-run"]').exists()).toBe(false)
    expect(toastSummaries()).toContain('Media job cancelled')
  })

  it('keeps the stream and shows the API detail when cancellation is rejected', async () => {
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'cancel failure')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()
    const source = latestEventSource()

    cancelMediaJob.mockRejectedValueOnce({
      response: { data: { detail: 'Job already finished' } },
    })
    await wrapper.get('[data-testid="cancel-run"]').trigger('click')
    await flushPromises()

    expect(wrapper.get('[data-testid="cancel-error"]').text()).toContain('Job already finished')
    expect(toastSummaries()).toContain('Cancel failed')
    expect(source.closed).toBe(false)
    expect(wrapper.get('[data-testid="cancel-run"]').exists()).toBe(true)

    await wrapper.get('[data-testid="cancel-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="cancel-error"]').exists()).toBe(false)
  })

  it('handles a terminal status event as a failed run with its error and closes the stream', async () => {
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'fail me')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()
    const source = latestEventSource()

    source.emit('status', { status: 'failed', error: 'Runner exited with code 1' })
    await flushPromises()

    expect(source.closed).toBe(true)
    expect(wrapper.get('[data-testid="stage-pill"]').text()).toBe('Failed')
    expect(wrapper.get('[data-testid="run-error"]').text()).toContain('Runner exited with code 1')
    expect(wrapper.find('[data-testid="cancel-run"]').exists()).toBe(false)
    expect(
      toastAdd.mock.calls.some(
        ([entry]) =>
          entry.summary === 'Media job failed' && entry.detail === 'Runner exited with code 1',
      ),
    ).toBe(true)
  })

  it('shows failed capability checks, disables submission, and re-checks on refresh', async () => {
    const failed = readyPresets({
      ready: false,
      capabilities: makeCapabilities({
        engineA: {
          ready: false,
          checks: [
            {
              id: 'binary',
              label: 'Binary probe',
              status: 'failed',
              detail: 'Binary missing at /opt/test',
            },
            { id: 'flags', label: 'Flag scan', status: 'ok', detail: 'all flags present' },
            { id: 'assets', label: 'Asset scan', status: 'skipped', detail: 'not checked' },
          ],
        },
      }),
    })
    fetchMediaPresets.mockReset().mockResolvedValueOnce(failed).mockResolvedValue(readyPresets())
    const wrapper = await mountReady()

    const banner = wrapper.get('[data-testid="capability-banner"]')
    expect(banner.classes()).toContain('state-banner--error')
    expect(banner.text()).toContain('Engine A is not ready')
    expect(banner.text()).toContain('Binary probe')
    expect(banner.text()).toContain('Binary missing at /opt/test')
    expect(banner.text()).toContain('Asset scan')
    expect(banner.text()).toContain('(skipped)')
    expect(banner.text()).not.toContain('Flag scan')

    await fillPrompt(wrapper, 'Blocked prompt')
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Resolve the capability check',
    )
    expect(fetchMediaPresets).toHaveBeenCalledTimes(1)

    await wrapper.get('[data-testid="capability-refresh"]').trigger('click')
    await flushPromises()

    expect(fetchMediaPresets).toHaveBeenLastCalledWith({ refresh: true })
    expect(wrapper.find('[data-testid="capability-banner"]').exists()).toBe(false)
    expect(wrapper.get('#media-prompt').element.value).toBe('Blocked prompt')
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(false)
  })

  it('treats a missing capability report as unavailable and disables submission', async () => {
    currentPresets = readyPresets({ capabilities: makeCapabilities().slice(1) })
    const wrapper = await mountReady()

    const banner = wrapper.get('[data-testid="capability-banner"]')
    expect(banner.text()).toContain('Media capability unavailable')
    expect(banner.text()).toContain('No readiness report is available for Engine A')

    await fillPrompt(wrapper, 'cannot run yet')
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Resolve the capability check',
    )
  })

  it('shows a retryable error empty state when presets fail to load', async () => {
    fetchMediaPresets
      .mockReset()
      .mockRejectedValueOnce(new Error('presets backend offline'))
      .mockResolvedValue(readyPresets())
    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Could not load media presets')
    expect(wrapper.text()).toContain('presets backend offline')
    expect(wrapper.find('[data-testid="media-composer"]').exists()).toBe(false)

    await wrapper.get('[data-testid="presets-retry"]').trigger('click')
    await flushPromises()
    expect(fetchMediaPresets).toHaveBeenLastCalledWith({ refresh: true })
    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)
  })

  it('shows an empty state when no media presets are offered', async () => {
    currentPresets = { ready: true, capabilities: [], presets: [], gpu_profiles: [] }
    const wrapper = await mountReady()

    expect(wrapper.text()).toContain('No media presets available')
    expect(wrapper.find('[data-testid="media-composer"]').exists()).toBe(false)
    expect(wrapper.get('[data-testid="presets-refresh-empty"]').exists()).toBe(true)
  })

  it('renders completed video and image cards with badges, downloads, and load more', async () => {
    const extra = completedImageJob({
      id: 'd4e5f6a1b2c3',
      artifact_path: 'jobs/d4e5f6a1b2c3/output.png',
      artifact_url: '/api/media/artifacts/d4e5f6a1b2c3',
      params: {
        prompt: 'Third generated still',
        ref_asset_ids: [],
        size: 'large',
        seed: 5,
        literal_prompt: false,
      },
    })
    completedHandler = (query) => {
      if ((query.offset ?? 0) === 0) {
        return {
          items: [completedVideoJob(), completedImageJob()],
          total: 3,
          limit: 50,
          offset: 0,
        }
      }
      return { items: [extra], total: 3, limit: 50, offset: 2 }
    }
    const wrapper = await mountReady()

    expect(wrapper.findAll('.media-card')).toHaveLength(2)
    const videoCard = wrapper.get('[data-job-id="a1b2c3d4e5f6"]')
    const video = videoCard.get('video')
    expect(video.attributes('controls')).toBeDefined()
    expect(video.attributes('playsinline')).toBeDefined()
    expect(video.attributes('preload')).toBe('metadata')
    expect(video.attributes('src')).toBe('/api/media/artifacts/a1b2c3d4e5f6')
    expect(videoCard.find('img').exists()).toBe(false)
    expect(videoCard.get('.media-card__badges').text()).toBe(
      '5.17s · 32kHz · 4× Test GPU TP4 · 18.2s',
    )
    expect(videoCard.text()).toContain('Ocean waves at dusk')
    const videoDownload = videoCard.get('[data-testid="gallery-download"]')
    expect(videoDownload.element.tagName).toBe('A')
    expect(videoDownload.attributes('href')).toBe('/api/media/artifacts/a1b2c3d4e5f6')
    expect(videoDownload.attributes('download')).toBe('output.mp4')
    expect(videoDownload.text()).toContain('Download')

    const imageCard = wrapper.get('[data-job-id="b2c3d4e5f6a1"]')
    const image = imageCard.get('img')
    expect(image.attributes('src')).toBe('/api/media/artifacts/b2c3d4e5f6a1')
    expect(image.attributes('alt')).toContain('Mountain sunrise through mist')
    expect(imageCard.find('video').exists()).toBe(false)
    expect(imageCard.get('.media-card__badges').text()).toBe('1024×768 · 1× Test GPU · 7.4s')
    expect(imageCard.text()).not.toContain('kHz')
    expect(imageCard.get('[data-testid="gallery-download"]').attributes('download')).toBe(
      'output.png',
    )
    expect(wrapper.get('[data-testid="media-gallery"]').text()).not.toMatch(/undefined|NaN/)

    expect(wrapper.get('[data-testid="gallery-load-more"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="media-gallery"]').text()).toContain(
      'Showing 2 of 3 completed jobs.',
    )
    await wrapper.get('[data-testid="gallery-load-more"]').trigger('click')
    await flushPromises()
    expect(fetchMediaJobs).toHaveBeenCalledWith({ status: 'completed', limit: 50, offset: 2 })
    expect(wrapper.findAll('.media-card')).toHaveLength(3)
    expect(wrapper.find('[data-testid="gallery-load-more"]').exists()).toBe(false)
  })

  it('confirms before deleting a completed job, then removes the card', async () => {
    completedPage = {
      items: [completedVideoJob(), completedImageJob()],
      total: 2,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    await wrapper
      .get('[data-job-id="a1b2c3d4e5f6"] [data-testid="gallery-delete"]')
      .trigger('click')
    expect(confirmRequire).toHaveBeenCalledTimes(1)
    expect(deleteMediaJob).not.toHaveBeenCalled()

    const options = confirmRequire.mock.calls[0][0]
    expect(options.header).toBe('Delete completed job')
    expect(options.acceptLabel).toBe('Delete job')
    expect(options.rejectLabel).toBe('Keep job')
    expect(options.message).toContain('Video job a1b2c3d4')
    expect(options.message).toContain('permanently')

    await options.accept()
    await flushPromises()
    expect(deleteMediaJob).toHaveBeenCalledWith('a1b2c3d4e5f6')
    expect(wrapper.find('[data-job-id="a1b2c3d4e5f6"]').exists()).toBe(false)
    expect(wrapper.findAll('.media-card')).toHaveLength(1)
    expect(wrapper.get('[data-testid="media-gallery"]').text()).toContain('1 completed')
    expect(toastSummaries()).toContain('Completed job deleted')
  })

  it('keeps the job when the delete confirmation is dismissed', async () => {
    completedPage = { items: [completedVideoJob()], total: 1, limit: 50, offset: 0 }
    const wrapper = await mountReady()

    await wrapper.get('[data-testid="gallery-delete"]').trigger('click')
    const options = confirmRequire.mock.calls[0][0]
    options.reject?.()
    options.onHide?.()
    await flushPromises()

    expect(deleteMediaJob).not.toHaveBeenCalled()
    expect(wrapper.find('[data-job-id="a1b2c3d4e5f6"]').exists()).toBe(true)
    expect(wrapper.findAll('.media-card')).toHaveLength(1)
  })

  it('shows an action error when deletion fails and keeps the card available', async () => {
    completedPage = { items: [completedVideoJob()], total: 1, limit: 50, offset: 0 }
    deleteMediaJob.mockRejectedValueOnce({
      response: { data: { detail: 'Job is still active' } },
    })
    const wrapper = await mountReady()

    await wrapper.get('[data-testid="gallery-delete"]').trigger('click')
    const options = confirmRequire.mock.calls[0][0]
    await options.accept()
    await flushPromises()

    expect(wrapper.get('[data-testid="gallery-action-error"]').text()).toContain(
      'Job is still active',
    )
    expect(wrapper.find('[data-job-id="a1b2c3d4e5f6"]').exists()).toBe(true)
    expect(toastSummaries()).toContain('Delete failed')

    await wrapper.get('[data-testid="gallery-action-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="gallery-action-error"]').exists()).toBe(false)
  })

  it('reuses a completed job: hydrates preset, GPU profile, prompt, params, and reference assets', async () => {
    const reuseParams = {
      prompt: 'Restored harbor at dusk',
      ref_asset_ids: ['asset-ref-a', 'asset-ref-b'],
      aspect_ratio: 'tall',
      megapixels: 0.9,
      duration: 7,
      steps: 15,
      sol_vae: true,
      seed: 'keep-me',
    }
    completedPage = {
      items: [
        completedVideoJob({
          gpu_profile: 'gpu-dual',
          gpu_profile_label: '2× Test GPU TP2',
          params: reuseParams,
          params_json: JSON.stringify(reuseParams),
        }),
      ],
      total: 1,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    // Mutate the composer first so hydration demonstrably overrides it.
    await wrapper.get('#media-preset').setValue('preset-video-alt')
    await flushPromises()
    expect(wrapper.get('#media-param-steps').element.value).toBe('14')
    await selectTab(wrapper, 'Image')
    expect(wrapper.get('#media-preset').element.value).toBe('preset-image')

    const composer = wrapper.get('[data-testid="media-composer"]').element
    const scrollSpy = vi.fn()
    composer.scrollIntoView = scrollSpy

    await wrapper.get('[data-testid="gallery-reuse"]').trigger('click')
    await flushPromises()
    await nextTick()

    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    expect(
      wrapper
        .findAll('[role="tab"]')
        .find((tab) => tab.text() === 'Video')
        .attributes('aria-selected'),
    ).toBe('true')
    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-dual')
    expect(wrapper.get('#media-prompt').element.value).toBe('Restored harbor at dusk')
    expect(wrapper.get('#media-param-aspect_ratio').element.value).toBe('tall')
    expect(wrapper.get('#media-param-megapixels').element.value).toBe('0.9')
    expect(wrapper.get('#media-param-duration').element.value).toBe('7')
    expect(wrapper.get('#media-param-steps').element.value).toBe('15')
    expect(wrapper.get('#media-param-sol_vae').element.checked).toBe(true)
    expect(wrapper.get('#media-param-seed').element.value).toBe('keep-me')
    expect(wrapper.get('[data-testid="advanced-settings"]').element.open).toBe(true)
    expect(wrapper.get('[data-testid="composer-notice"]').text()).toContain(
      'Loaded Video Preset settings from completed job a1b2c3d4.',
    )
    expect(
      wrapper.findAll('[data-asset-id]').map((chip) => chip.attributes('data-asset-id')),
    ).toEqual(['asset-ref-a', 'asset-ref-b'])
    expect(wrapper.findAll('.media-ref__thumb').map((node) => node.attributes('src'))).toEqual([
      '/api/media/assets/asset-ref-a',
      '/api/media/assets/asset-ref-b',
    ])
    expect(document.activeElement).toBe(wrapper.get('#media-prompt').element)
    expect(scrollSpy).toHaveBeenCalled()
    expect(scrollSpy.mock.calls[0][0]).toEqual({ behavior: 'smooth', block: 'start' })
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(false)

    let payload
    createMediaJob.mockImplementation(async (body) => {
      payload = body
      return jobWithId('c3d4e5f6a1b2', {
        status: 'queued',
        preset_id: body.preset_id,
        gpu_profile: body.gpu_profile,
        params: { ...body.params, prompt: body.prompt, ref_asset_ids: body.ref_asset_ids },
        progress: { stage: '', step: null, total_steps: null, elapsed_s: 0, message: null },
      })
    })
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()

    expect(payload).toEqual({
      preset_id: 'preset-video',
      gpu_profile: 'gpu-dual',
      prompt: 'Restored harbor at dusk',
      ref_asset_ids: ['asset-ref-a', 'asset-ref-b'],
      params: {
        aspect_ratio: 'tall',
        megapixels: 0.9,
        duration: 7,
        steps: 15,
        sol_vae: true,
        seed: 'keep-me',
      },
    })
  })

  it('reports an error when a completed job references a preset that is no longer offered', async () => {
    completedPage = {
      items: [completedVideoJob({ preset_id: 'preset-removed' })],
      total: 1,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    await wrapper.get('[data-testid="gallery-reuse"]').trigger('click')
    await flushPromises()

    expect(toastAdd.mock.calls.some(([entry]) => entry.summary === 'Preset unavailable')).toBe(true)
    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    expect(wrapper.get('#media-prompt').element.value).toBe('')
  })

  it('keeps gallery load errors retryable and recovers on retry', async () => {
    let completedCalls = 0
    fetchMediaJobs.mockImplementation(async (query = {}) => {
      if (query.status === 'completed') {
        completedCalls += 1
        if (completedCalls === 1) {
          throw { response: { data: { detail: 'Gallery database offline' } } }
        }
        return { items: [completedVideoJob()], total: 1, limit: 50, offset: 0 }
      }
      return { items: [], total: 0, limit: 20, offset: 0 }
    })
    const wrapper = await mountReady()

    expect(wrapper.get('[data-testid="gallery-error"]').text()).toContain(
      'Gallery database offline',
    )
    expect(wrapper.text()).not.toContain('No finished media yet')
    expect(wrapper.findAll('.media-card')).toHaveLength(0)

    await wrapper.get('[data-testid="gallery-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="gallery-error"]').exists()).toBe(false)
    expect(wrapper.findAll('.media-card')).toHaveLength(1)

    await wrapper.get('[data-testid="media-gallery"] button').trigger('click')
    await flushPromises()
    expect(completedCalls).toBe(3)
  })

  it('shows an active lookup error and reconnects when retried', async () => {
    let lookups = 0
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    fetchMediaJobs.mockImplementation(async (query = {}) => {
      if (query.status === 'completed') {
        return { items: [], total: 0, limit: 50, offset: 0 }
      }
      lookups += 1
      if (lookups === 1) {
        throw { response: { data: { detail: 'Active job lookup failed' } } }
      }
      return { items: [active], total: 1, limit: 20, offset: 0 }
    })
    const wrapper = await mountReady()

    expect(wrapper.get('[data-testid="active-lookup-error"]').text()).toContain(
      'Active job lookup failed',
    )
    expect(wrapper.text()).not.toContain('No active run')

    await wrapper.get('[data-testid="active-lookup-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="active-lookup-error"]').exists()).toBe(false)
    expect(wrapper.get('[data-testid="active-job-card"]').exists()).toBe(true)
    expect(FakeEventSource.instances).toHaveLength(1)
  })

  it('disables the submit button and ignores repeat clicks while a submission is pending', async () => {
    const wrapper = await mountReady()
    const pending = deferred()
    createMediaJob.mockReturnValue(pending.promise)
    await fillPrompt(wrapper, 'only once')
    const submit = wrapper.get('[data-testid="media-submit"]')

    await submit.trigger('click')
    await nextTick()
    expect(createMediaJob).toHaveBeenCalledTimes(1)
    expect(submit.element.disabled).toBe(true)

    await submit.trigger('click')
    expect(createMediaJob).toHaveBeenCalledTimes(1)

    pending.resolve(
      jobWithId('c3d4e5f6a1b2', {
        status: 'queued',
        progress: { stage: '', step: null, total_steps: null, elapsed_s: 0, message: null },
      }),
    )
    await flushPromises()
    expect(createMediaJob).toHaveBeenCalledTimes(1)
    expect(wrapper.get('[data-testid="active-job-card"]').exists()).toBe(true)
  })

  it('bounds replayed logs in the viewer to the most recent lines', async () => {
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'many logs')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()
    const source = latestEventSource()
    const lines = Array.from(
      { length: 2005 },
      (_, index) => `entry-${String(index).padStart(4, '0')}`,
    )
    source.emit('snapshot', {
      job: active,
      progress: active.progress,
      logs: lines,
      done: false,
    })
    await flushPromises()

    expect(wrapper.get('[data-testid="run-logs"] summary').text()).toContain('2000 lines')
    expect(wrapper.text()).toContain('entry-2004')
    expect(wrapper.text()).not.toContain('entry-0000')
  })

  it('falls back to URL builders when a job omits convenience URLs', async () => {
    completedPage = {
      items: [completedVideoJob({ artifact_url: null })],
      total: 1,
      limit: 50,
      offset: 0,
    }
    activePage = {
      items: [jobWithId('c3d4e5f6a1b2', { status: 'running', events_url: null })],
      total: 1,
      limit: 20,
      offset: 0,
    }
    const wrapper = await mountReady()

    expect(wrapper.get('[data-job-id="a1b2c3d4e5f6"] video').attributes('src')).toBe(
      '/api/media/artifacts/a1b2c3d4e5f6',
    )
    expect(
      wrapper
        .get('[data-job-id="a1b2c3d4e5f6"] [data-testid="gallery-download"]')
        .attributes('href'),
    ).toBe('/api/media/artifacts/a1b2c3d4e5f6')
    expect(latestEventSource().url).toBe('/api/media/jobs/c3d4e5f6a1b2/events')
  })

  it('disables submission when the preset has no available GPU profile', async () => {
    currentPresets = readyPresets({ gpu_profiles: [] })
    const wrapper = await mountReady()

    expect(wrapper.text()).toContain('No GPU profile is available for this preset.')
    expect(wrapper.get('#media-gpu-profile').element.disabled).toBe(true)
    await fillPrompt(wrapper, 'needs a gpu')
    expect(wrapper.get('[data-testid="media-submit"]').element.disabled).toBe(true)
    expect(wrapper.get('[data-testid="submit-blocked-hint"]').text()).toContain(
      'Choose an available GPU profile',
    )
  })

  it('clears a pending reconnect timer when the workspace unmounts', async () => {
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'unmount')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()
    const source = latestEventSource()

    vi.useFakeTimers()
    source.emit('error')
    await vi.advanceTimersByTimeAsync(0)
    expect(wrapper.get('[data-testid="connection-state"]').text()).toContain(
      'Reconnecting live updates',
    )
    wrapper.unmount()
    await vi.advanceTimersByTimeAsync(20000)
    await vi.advanceTimersByTimeAsync(0)
    expect(FakeEventSource.instances).toHaveLength(1)
    expect(source.closed).toBe(true)
    vi.useRealTimers()
  })

  it('shows a retryable live-update failure when EventSource is unavailable', async () => {
    vi.stubGlobal('EventSource', undefined)
    const wrapper = await mountReady()
    const active = jobWithId('c3d4e5f6a1b2', { status: 'running' })
    createMediaJob.mockResolvedValue(active)
    await fillPrompt(wrapper, 'no eventsource')
    await wrapper.get('[data-testid="media-submit"]').trigger('click')
    await flushPromises()

    expect(wrapper.get('[data-testid="connection-error"]').text()).toContain(
      'Live updates are not supported in this browser.',
    )
    expect(wrapper.find('[data-testid="connection-error"] button').exists()).toBe(true)
    expect(wrapper.get('[data-testid="active-job-card"]').exists()).toBe(true)
  })

  it('renders the embedded Generate section without an h1, page shell, or inline gallery', async () => {
    const wrapper = await mountReady({ props: { embedded: true, showGallery: false } })

    expect(wrapper.find('h1').exists()).toBe(false)
    expect(wrapper.get('.page-header h2').text()).toBe('Generate')
    const root = wrapper.get('.media-workspace')
    expect(root.classes()).toContain('media-workspace--embedded')
    expect(root.classes()).not.toContain('page-shell')
    expect(wrapper.find('[data-testid="presets-refresh"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="media-composer"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="active-run"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="media-gallery"]').exists()).toBe(false)
  })

  it('keeps the page shell and inline gallery in the default non-embedded mode', async () => {
    const wrapper = await mountReady()

    expect(wrapper.get('h1').text()).toBe('Media')
    expect(wrapper.get('.media-workspace').classes()).toContain('page-shell')
    expect(wrapper.find('[data-testid="media-gallery"]').exists()).toBe(true)
  })

  it('hydrates a pending gallery reuse handoff through the existing reuse path', async () => {
    const reuseParams = {
      prompt: 'Restored harbor at dusk',
      ref_asset_ids: ['asset-ref-a', 'asset-ref-b'],
      aspect_ratio: 'tall',
      megapixels: 0.9,
      duration: 7,
      steps: 15,
      sol_vae: true,
      seed: 'keep-me',
    }
    const pending = completedVideoJob({
      gpu_profile: 'gpu-dual',
      params: reuseParams,
      params_json: JSON.stringify(reuseParams),
    })

    const wrapper = await mountReady({ props: { embedded: true, showGallery: false } })
    await wrapper.setProps({ pendingReuse: pending })
    await flushPromises()
    await nextTick()

    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    expect(wrapper.get('#media-gpu-profile').element.value).toBe('gpu-dual')
    expect(wrapper.get('#media-prompt').element.value).toBe('Restored harbor at dusk')
    expect(wrapper.get('#media-param-aspect_ratio').element.value).toBe('tall')
    expect(wrapper.get('#media-param-duration').element.value).toBe('7')
    expect(wrapper.get('#media-param-steps').element.value).toBe('15')
    expect(wrapper.get('#media-param-sol_vae').element.checked).toBe(true)
    expect(wrapper.get('#media-param-seed').element.value).toBe('keep-me')
    expect(wrapper.get('[data-testid="advanced-settings"]').element.open).toBe(true)
    expect(wrapper.get('[data-testid="composer-notice"]').text()).toContain(
      'Loaded Video Preset settings from completed job a1b2c3d4.',
    )
    expect(
      wrapper.findAll('[data-asset-id]').map((chip) => chip.attributes('data-asset-id')),
    ).toEqual(['asset-ref-a', 'asset-ref-b'])
    expect(wrapper.emitted('reuse-consumed')).toHaveLength(1)
    expect(wrapper.emitted('reuse-consumed')[0][0]).toEqual(pending)

    // The hub clears the handoff before a later reuse of the same job.
    await wrapper.setProps({ pendingReuse: null })
    await nextTick()
    await wrapper.setProps({ pendingReuse: pending })
    await flushPromises()
    expect(wrapper.emitted('reuse-consumed')).toHaveLength(2)
  })

  it('consumes a handoff for a preset that is no longer offered without changing the composer', async () => {
    const pending = completedVideoJob({ preset_id: 'preset-removed' })
    const wrapper = await mountReady({
      props: { embedded: true, showGallery: false, pendingReuse: pending },
    })
    await flushPromises()

    expect(toastAdd.mock.calls.some(([entry]) => entry.summary === 'Preset unavailable')).toBe(true)
    expect(wrapper.emitted('reuse-consumed')).toHaveLength(1)
    expect(wrapper.get('#media-preset').element.value).toBe('preset-video')
    expect(wrapper.get('#media-prompt').element.value).toBe('')
  })
})
