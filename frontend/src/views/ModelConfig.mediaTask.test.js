import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { enableAutoUnmount, mount, flushPromises } from '@vue/test-utils'
import { computed } from 'vue'

import { readDraft, writeDraft } from '@/composables/useDraftGuard'
import { AUDIO_ENGINE_IDS } from '@/engines/registry'

enableAutoUnmount(afterEach)

import ModelConfig from './ModelConfig.vue'

const {
  toastAdd,
  fetchModels,
  startModel,
  fetchRuntimePlanState,
  fetchRuntimePlan,
  fetchGpuList,
  invalidateRuntimePlan,
  fetchEngineDescriptors,
  engineDescriptors,
  engineRuntime,
  storeQuantization,
} = vi.hoisted(() => ({
  toastAdd: vi.fn(),
  fetchModels: vi.fn(),
  startModel: vi.fn(),
  fetchRuntimePlanState: vi.fn(),
  fetchRuntimePlan: vi.fn().mockResolvedValue(undefined),
  fetchGpuList: vi.fn(),
  invalidateRuntimePlan: vi.fn(),
  fetchEngineDescriptors: vi.fn(),
  engineDescriptors: [],
  engineRuntime: {
    runtimePlanState: { applicable: false, stale: false },
    runtimePlan: { applicable: false, pending: false, changes: [], reason: null },
  },
  storeQuantization: {
    id: 'model-1',
    display_name: 'Fixture media model',
    base_model_name: 'Fixture media model',
    huggingface_id: 'org/fixture-media-model',
    quantization: 'Q4_K_M',
    format: 'gguf',
    compatible_engines: undefined,
    artifact: {},
  },
}))

vi.mock('axios', () => ({
  default: {
    defaults: {},
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    interceptors: { request: { use: vi.fn() }, response: { use: vi.fn() } },
  },
}))

vi.mock('vue-router', () => ({
  useRoute: () => ({ params: { id: 'model-1' } }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  onBeforeRouteLeave: () => {},
  RouterLink: { props: ['to'], template: '<a><slot /></a>' },
}))

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: vi.fn() }),
}))

vi.mock('@/stores/models', () => ({
  useModelStore: () => ({
    models: [
      {
        base_model_name: 'Fixture media model',
        huggingface_id: 'org/fixture-media-model',
        quantizations: [storeQuantization],
      },
    ],
    allQuantizations: [],
    fetchModels,
    startModel,
  }),
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => ({
    runtimePlanState: engineRuntime.runtimePlanState,
    runtimePlan: engineRuntime.runtimePlan,
    engineDescriptors,
    fetchRuntimePlanState,
    fetchRuntimePlan,
    fetchGpuList,
    fetchEngineDescriptors,
    invalidateRuntimePlan,
  }),
}))

import axios from 'axios'

const SERVING_ENGINE = 'fixture_serving_engine'
const SECOND_SERVING_ENGINE = 'fixture_second_serving_engine'
const HANDLER_ALPHA = 'fixture_task_runner_alpha'
const HANDLER_BETA = 'fixture_task_runner_beta'
const HANDLER_DORMANT = 'fixture_task_runner_dormant'
const KIND_ALPHA = 'kind_alpha'
const KIND_BETA = 'kind_beta'

const NONE_HINT =
  'Image and video generation requests forward to the serving engine; use the handler only if you want Studio to run one-shot media jobs.'

function fixtureEngineDescriptors() {
  return [
    {
      id: SERVING_ENGINE,
      label: 'Fixture serving engine',
      runnable: true,
      enabled: true,
      installed_versions: 1,
      artifact_formats: ['gguf'],
    },
    {
      id: SECOND_SERVING_ENGINE,
      label: 'Second serving engine',
      runnable: true,
      enabled: true,
      installed_versions: 1,
      artifact_formats: ['gguf'],
    },
    {
      id: HANDLER_ALPHA,
      label: 'Fixture task runner',
      runnable: true,
      enabled: true,
      installed_versions: 1,
      media_task_handler: true,
      media_task_kinds: [
        {
          id: KIND_ALPHA,
          label: 'Still frames',
          endpoint: '/v1/images/generations',
          presets: [
            { id: 'preset_crisp', label: 'Crisp preset' },
            { id: 'preset_soft', label: 'Soft preset' },
          ],
          gpu_profiles: [
            { id: 'profile_small', label: 'Small profile' },
            { id: 'profile_wide', label: 'Wide profile' },
          ],
        },
        {
          id: KIND_BETA,
          label: 'Moving frames',
          endpoint: '/v1/videos/generations',
          presets: [{ id: 'preset_motion', label: 'Motion preset' }],
          gpu_profiles: [{ id: 'profile_pair', label: 'Paired profile' }],
        },
      ],
    },
    {
      id: HANDLER_BETA,
      label: 'Second task runner',
      runnable: true,
      enabled: true,
      installed_versions: 1,
      media_task_handler: true,
      media_task_kinds: [
        {
          id: KIND_BETA,
          label: 'Moving frames',
          endpoint: '/v1/videos/generations',
          presets: [{ id: 'preset_short', label: 'Short preset' }],
          gpu_profiles: [{ id: 'profile_single', label: 'Single profile' }],
        },
      ],
    },
    {
      id: HANDLER_DORMANT,
      label: 'Dormant task runner',
      runnable: false,
      enabled: true,
      installed_versions: 0,
      media_task_handler: true,
      media_task_kinds: [
        {
          id: KIND_ALPHA,
          label: 'Still frames',
          endpoint: '/v1/images/generations',
          presets: [{ id: 'preset_dormant', label: 'Dormant preset' }],
          gpu_profiles: [{ id: 'profile_dormant', label: 'Dormant profile' }],
        },
      ],
    },
  ]
}

function clone(value) {
  return JSON.parse(JSON.stringify(value))
}

function baseConfig(media = {}) {
  return {
    engine: SERVING_ENGINE,
    engines: {
      [SERVING_ENGINE]: { temperature: 0.7 },
      [SECOND_SERVING_ENGINE]: { temperature: 0.5 },
    },
    ...media,
  }
}

function samplingRegistry() {
  return {
    sections: [
      {
        id: 'sampling',
        label: 'Sampling',
        params: [
          {
            key: 'temperature',
            label: 'Temperature',
            type: 'float',
            scalar_type: 'float',
            value_kind: 'scalar',
            default: 0.8,
            primary_flag: '--temperature',
            flags: ['--temperature', '--temp'],
            supported: true,
          },
        ],
      },
    ],
    scan_error: null,
    scan_pending: false,
  }
}

function emptyRegistry() {
  return { sections: [], scan_error: null, scan_pending: false }
}

const buttonStub = {
  props: ['label', 'icon', 'text', 'severity', 'loading', 'outlined', 'rounded', 'disabled'],
  emits: ['click'],
  template:
    '<button :data-label="label" :disabled="disabled" @click="!disabled && $emit(`click`)">{{ label }}</button>',
}

const textInputStub = {
  props: ['modelValue', 'placeholder', 'disabled', 'id'],
  emits: ['update:modelValue'],
  template:
    '<input :id="id" :value="modelValue ?? ``" :placeholder="placeholder" :disabled="disabled" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

const textareaStub = {
  props: ['modelValue', 'rows', 'readonly'],
  emits: ['update:modelValue'],
  template:
    '<textarea :value="modelValue ?? ``" :readonly="readonly" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

const selectStub = {
  props: [
    'modelValue',
    'options',
    'optionLabel',
    'optionValue',
    'optionDisabled',
    'inputId',
    'labelId',
    'ariaLabel',
    'pt',
    'disabled',
  ],
  emits: ['update:modelValue'],
  setup(props) {
    return {
      describedBy: computed(() => props.pt?.label?.['aria-describedby'] || ''),
    }
  },
  template: `
    <select
      :id="inputId || labelId"
      :aria-label="ariaLabel"
      :aria-describedby="describedBy"
      :disabled="disabled"
      :value="modelValue ?? ''"
      @change="$emit('update:modelValue', $event.target.value)"
    >
      <option
        v-for="option in options || []"
        :key="option.value"
        :value="option.value"
        :disabled="Boolean(optionDisabled ? option[optionDisabled] : option.disabled)"
      >{{ optionLabel ? option[optionLabel] : option.label }}</option>
    </select>
  `,
}

function mountView() {
  return mount(ModelConfig, {
    global: {
      directives: { tooltip: () => {} },
      stubs: {
        Button: buttonStub,
        Tag: { props: ['value'], template: '<span>{{ value }}</span>' },
        InputText: textInputStub,
        InputNumber: textInputStub,
        ToggleSwitch: {
          props: ['modelValue', 'inputId'],
          emits: ['update:modelValue'],
          template:
            '<input :id="inputId" type="checkbox" :checked="Boolean(modelValue)" @change="$emit(`update:modelValue`, $event.target.checked)" />',
        },
        Select: selectStub,
        InputTags: {
          props: ['modelValue', 'id'],
          emits: ['update:modelValue'],
          template:
            '<input :id="id" :value="Array.isArray(modelValue) ? modelValue.join(`,`) : ``" @input="$emit(`update:modelValue`, $event.target.value ? $event.target.value.split(`,`) : [])" />',
        },
        Message: { template: '<div><slot /></div>' },
        Textarea: textareaStub,
        MultiSelect: {
          props: ['modelValue'],
          emits: ['update:modelValue'],
          template: '<div class="multiselect-stub" />',
        },
        Checkbox: {
          props: ['modelValue', 'inputId', 'binary'],
          emits: ['update:modelValue'],
          template:
            '<input type="checkbox" :id="inputId" :checked="Boolean(modelValue)" @change="$emit(`update:modelValue`, $event.target.checked)" />',
        },
        Slider: true,
        LoadingState: { template: '<div>loading</div>' },
        EmptyState: { template: '<div><slot /></div>' },
        PageHeader: {
          template: '<div><slot name="start" /><slot name="title" /><slot name="actions" /></div>',
        },
        Dialog: {
          props: ['visible', 'header'],
          emits: ['update:visible', 'show'],
          watch: {
            visible: {
              immediate: true,
              handler(value) {
                if (value) this.$emit('show')
              },
            },
          },
          template: '<div v-if="visible" class="dialog-stub"><slot /><slot name="footer" /></div>',
        },
        AudioModelConfig: { props: ['config'], template: '<div class="audio-config-stub" />' },
      },
    },
  })
}

async function settleView(wrapper) {
  await vi.waitFor(() => expect(wrapper.vm.loading).toBe(false))
  await flushPromises()
  await wrapper.vm.$nextTick()
  await flushPromises()
}

function selectValue(wrapper, id) {
  return wrapper.get(`#${id}`).element.value
}

async function choose(wrapper, id, value) {
  await wrapper.get(`#${id}`).setValue(value)
  await flushPromises()
}

function normalizedText(element) {
  return element.text().replace(/\s+/g, ' ').trim()
}

async function save(wrapper) {
  await wrapper.get('button[data-label="Save changes"]').trigger('click')
  await flushPromises()
}

function lastPutPayload() {
  return vi.mocked(axios.put).mock.calls.at(-1)[1]
}

let configPayload
let paramRegistryPayload
let templatePayload
let templateApplyConfig

beforeEach(() => {
  sessionStorage.clear()
  storeQuantization.format = 'gguf'
  storeQuantization.compatible_engines = [SERVING_ENGINE, SECOND_SERVING_ENGINE]
  storeQuantization.artifact = {}
  engineDescriptors.splice(0, engineDescriptors.length, ...fixtureEngineDescriptors())
  engineRuntime.runtimePlanState.applicable = false
  engineRuntime.runtimePlanState.stale = false
  delete engineRuntime.runtimePlan.models
  delete engineRuntime.runtimePlan.launch_manifests
  toastAdd.mockReset()
  fetchModels.mockReset()
  startModel.mockReset()
  startModel.mockResolvedValue({ status: 'running' })
  fetchRuntimePlanState.mockReset()
  fetchRuntimePlanState.mockResolvedValue(undefined)
  fetchRuntimePlan.mockReset()
  fetchRuntimePlan.mockResolvedValue(undefined)
  fetchGpuList.mockReset()
  fetchGpuList.mockResolvedValue({
    vendor: null,
    device_count: 0,
    gpus: [],
    cpu_only_mode: true,
  })
  fetchEngineDescriptors.mockReset()
  fetchEngineDescriptors.mockResolvedValue(engineDescriptors)
  invalidateRuntimePlan.mockReset()
  vi.mocked(axios.get).mockReset()
  vi.mocked(axios.post).mockReset()
  vi.mocked(axios.put).mockReset()

  configPayload = baseConfig()
  paramRegistryPayload = samplingRegistry()
  templatePayload = []
  templateApplyConfig = baseConfig()

  vi.mocked(axios.get).mockImplementation((url) => {
    if (url === '/api/models/model-1/config') return Promise.resolve({ data: clone(configPayload) })
    if (url === '/api/models/param-registry') {
      return Promise.resolve({ data: clone(paramRegistryPayload) })
    }
    if (url === '/api/models/model-1/saved-command') {
      return Promise.resolve({ data: { ok: true, cmd: 'saved-cmd' } })
    }
    if (url === '/api/gpu-list') {
      return Promise.resolve({
        data: { vendor: null, device_count: 0, gpus: [], cpu_only_mode: true },
      })
    }
    if (url === '/api/model-config-templates') {
      return Promise.resolve({ data: clone(templatePayload) })
    }
    if (url === '/api/media/presets') {
      return Promise.resolve({
        data: {
          presets: [
            {
              id: 'preset_motion',
              label: 'Motion preset',
              engine_id: HANDLER_ALPHA,
              engine_label: 'Fixture task runner',
              kind: KIND_BETA,
              kind_label: 'Moving frames',
              model_path: '/models/motion',
              params: [
                {
                  key: 'aspect_ratio',
                  label: 'Aspect ratio',
                  type: 'enum',
                  choices: ['16:9', '9:16'],
                  default: '16:9',
                },
                { key: 'sol_vae', label: 'Sol VAE', type: 'boolean', default: true },
              ],
              defaults: { aspect_ratio: '16:9', sol_vae: true },
              allowed_gpu_profiles: ['profile_pair', 'profile_wide'],
              max_reference_images: 2,
            },
          ],
          gpu_profiles: [
            { id: 'profile_pair', label: 'Paired profile' },
            { id: 'profile_wide', label: 'Wide profile' },
          ],
        },
      })
    }
    throw new Error(`Unexpected GET ${url}`)
  })

  vi.mocked(axios.post).mockImplementation((url, body) => {
    if (url === '/api/models/model-1/preview-command') {
      return Promise.resolve({ data: { ok: true, cmd: JSON.stringify(body) } })
    }
    if (url === '/api/models/model-1/config/apply-template') {
      return Promise.resolve({
        data: { config: clone(templateApplyConfig), template_name: 'Fixture template' },
      })
    }
    if (url === '/api/models/model-1/config/save-template') {
      return Promise.resolve({ data: { ok: true } })
    }
    throw new Error(`Unexpected POST ${url}`)
  })

  // Echo the PUT body so the view's post-save reload mirrors the backend response.
  vi.mocked(axios.put).mockImplementation((url, body) => Promise.resolve({ data: clone(body) }))
})

afterEach(() => {
  sessionStorage.clear()
})

describe('ModelConfig media task handler', () => {
  it('loads a saved handler and saves edited handler, preset, and GPU profile as top-level keys', async () => {
    configPayload = baseConfig({
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_ALPHA]: 'preset_crisp' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_wide' },
    })
    const wrapper = mountView()
    await settleView(wrapper)

    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_ALPHA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_crisp')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`)).toBe('profile_wide')
    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_ALPHA)
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
    expect(wrapper.findAll('fieldset')).toHaveLength(2)

    const hint = normalizedText(wrapper.get('#media-task-handler-hint'))
    expect(hint).toContain('/v1/images/generations and /v1/videos/generations')
    expect(hint).toContain('Fixture task runner')
    expect(hint).toContain('evict overlapping LLM servers')

    await choose(wrapper, 'media-task-handler', HANDLER_BETA)
    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_BETA)
    expect(wrapper.vm.config.media_task_presets).toEqual({})
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({})
    expect(wrapper.vm.hasUnsavedChanges).toBe(true)
    expect(wrapper.findAll('fieldset')).toHaveLength(1)
    expect(selectValue(wrapper, `media-task-preset-${KIND_BETA}`)).toBe('')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_BETA}`)).toBe('')
    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toContain(
      '/v1/videos/generations run one-shot media jobs on Second task runner',
    )

    await choose(wrapper, `media-task-preset-${KIND_BETA}`, 'preset_short')
    await choose(wrapper, `media-task-gpu-profile-${KIND_BETA}`, 'profile_single')
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_BETA]: 'preset_short' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_BETA]: 'profile_single' })

    const reviewKeys = wrapper.vm.configChangeGroups.flatMap((group) =>
      group.rows.map((row) => row.key),
    )
    expect(reviewKeys).toEqual(
      expect.arrayContaining([
        'media_task_handler',
        'media_task_presets',
        'media_task_gpu_profiles',
      ]),
    )

    await save(wrapper)

    expect(axios.put).toHaveBeenCalledTimes(1)
    expect(vi.mocked(axios.put).mock.calls.at(-1)[0]).toBe('/api/models/model-1/config')
    const payload = lastPutPayload()
    expect(payload.media_task_handler).toBe(HANDLER_BETA)
    expect(payload.media_task_presets).toEqual({ [KIND_BETA]: 'preset_short' })
    expect(payload.media_task_gpu_profiles).toEqual({ [KIND_BETA]: 'profile_single' })
    expect(payload.engines[SERVING_ENGINE]).not.toHaveProperty('media_task_handler')
    expect(payload.engines[SERVING_ENGINE]).not.toHaveProperty('media_task_presets')
    expect(payload.engines[SERVING_ENGINE]).not.toHaveProperty('media_task_gpu_profiles')
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_BETA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_BETA}`)).toBe('preset_short')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_BETA}`)).toBe('profile_single')
  })

  it('keeps the legacy payload unchanged when no handler is configured', async () => {
    configPayload = baseConfig()
    const wrapper = mountView()
    await settleView(wrapper)

    expect(selectValue(wrapper, 'media-task-handler')).toBe('')
    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toBe(NONE_HINT)
    expect(wrapper.findAll('fieldset')).toHaveLength(0)
    expect(wrapper.vm.config).not.toHaveProperty('media_task_handler')
    expect(wrapper.vm.config).not.toHaveProperty('media_task_presets')
    expect(wrapper.vm.config).not.toHaveProperty('media_task_gpu_profiles')
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)

    await wrapper.get('button[data-label="Live preview"]').trigger('click')
    await flushPromises()
    const previewCall = vi
      .mocked(axios.post)
      .mock.calls.find(([url]) => url === '/api/models/model-1/preview-command')
    expect(previewCall).toBeDefined()
    expect(Object.keys(previewCall[1]).sort()).toEqual(['engine', 'engines'])

    // Make an unrelated legacy edit so Save is enabled, then confirm the payload
    // still carries no media-task keys.
    await wrapper.get('input[placeholder="0.8"]').setValue('0.9')
    await save(wrapper)

    const payload = lastPutPayload()
    expect(Object.keys(payload).sort()).toEqual(['engine', 'engines'])
    expect(payload).not.toHaveProperty('media_task_handler')
    expect(payload).not.toHaveProperty('media_task_presets')
    expect(payload).not.toHaveProperty('media_task_gpu_profiles')
  })

  it('sends explicit empty media-task values when a selection is cleared before saving', async () => {
    configPayload = baseConfig()
    const wrapper = mountView()
    await settleView(wrapper)

    await choose(wrapper, 'media-task-handler', HANDLER_ALPHA)
    expect(wrapper.vm.hasUnsavedChanges).toBe(true)
    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_ALPHA)
    expect(wrapper.findAll('fieldset')).toHaveLength(2)

    await choose(wrapper, 'media-task-handler', '')
    expect(wrapper.vm.config.media_task_handler).toBe('')
    expect(wrapper.vm.config.media_task_presets).toEqual({})
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({})
    expect(wrapper.findAll('fieldset')).toHaveLength(0)
    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toBe(NONE_HINT)

    await save(wrapper)
    const payload = lastPutPayload()
    expect(payload.media_task_handler).toBe('')
    expect(payload.media_task_presets).toEqual({})
    expect(payload.media_task_gpu_profiles).toEqual({})
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
  })

  it('preserves the handler and its overrides when the serving engine changes', async () => {
    configPayload = baseConfig({
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_ALPHA]: 'preset_crisp' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_wide' },
    })
    const wrapper = mountView()
    await settleView(wrapper)

    const engineButton = wrapper
      .findAll('.engine-option')
      .find((button) => button.text().includes('Second serving engine'))
    expect(engineButton).toBeDefined()
    await engineButton.trigger('click')
    await flushPromises()
    await vi.waitFor(() => expect(wrapper.vm.config.engine).toBe(SECOND_SERVING_ENGINE))

    expect(wrapper.vm.config.temperature).toBe(0.5)
    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_ALPHA)
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_ALPHA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_crisp')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`)).toBe('profile_wide')

    await save(wrapper)
    const payload = lastPutPayload()
    expect(payload.engine).toBe(SECOND_SERVING_ENGINE)
    expect(payload.media_task_handler).toBe(HANDLER_ALPHA)
    expect(payload.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(payload.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(payload.engines[SECOND_SERVING_ENGINE]).not.toHaveProperty('media_task_handler')
    expect(payload.engines[SECOND_SERVING_ENGINE]).not.toHaveProperty('media_task_presets')
  })

  it('keeps media task keys with an empty parameter registry and restores them on reset', async () => {
    configPayload = baseConfig({
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_ALPHA]: 'preset_crisp' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_wide' },
    })
    paramRegistryPayload = emptyRegistry()
    const wrapper = mountView()
    await settleView(wrapper)

    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_ALPHA)
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_ALPHA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_crisp')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`)).toBe('profile_wide')

    await choose(wrapper, `media-task-preset-${KIND_ALPHA}`, 'preset_soft')
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_soft' })
    expect(wrapper.vm.hasUnsavedChanges).toBe(true)

    await wrapper.get('button[data-label="Reset to saved"]').trigger('click')
    await flushPromises()

    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_ALPHA)
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_crisp')
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
  })

  it('shows a saved unavailable handler and clears it with explicit empty maps', async () => {
    configPayload = baseConfig({
      media_task_handler: HANDLER_DORMANT,
      media_task_presets: { [KIND_ALPHA]: 'preset_dormant' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_dormant' },
    })
    const wrapper = mountView()
    await settleView(wrapper)

    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_DORMANT)
    const dormantOption = wrapper
      .get('#media-task-handler')
      .findAll('option')
      .find((option) => option.attributes('value') === HANDLER_DORMANT)
    expect(dormantOption).toBeDefined()
    expect(dormantOption.attributes('disabled')).toBeDefined()
    expect(dormantOption.text()).toContain('saved, needs active install')
    const hint = normalizedText(wrapper.get('#media-task-handler-hint'))
    expect(hint).toContain(
      'Dormant task runner is saved for this model, but it is unavailable. It needs an active install.',
    )
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_dormant')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`)).toBe('profile_dormant')

    await choose(wrapper, 'media-task-handler', '')
    expect(wrapper.vm.config.media_task_handler).toBe('')
    expect(wrapper.vm.config.media_task_presets).toEqual({})
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({})
    expect(wrapper.findAll('fieldset')).toHaveLength(0)

    await save(wrapper)
    const payload = lastPutPayload()
    expect(payload.media_task_handler).toBe('')
    expect(payload.media_task_presets).toEqual({})
    expect(payload.media_task_gpu_profiles).toEqual({})
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
  })

  it('keeps a saved handler visible when no descriptor offers it', async () => {
    engineDescriptors.splice(
      0,
      engineDescriptors.length,
      ...fixtureEngineDescriptors().filter((descriptor) => descriptor.id !== HANDLER_ALPHA),
    )
    configPayload = baseConfig({
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_ALPHA]: 'preset_crisp' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_wide' },
    })
    const wrapper = mountView()
    await settleView(wrapper)

    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_ALPHA)
    const savedOption = wrapper
      .get('#media-task-handler')
      .findAll('option')
      .find((option) => option.attributes('value') === HANDLER_ALPHA)
    expect(savedOption).toBeDefined()
    expect(savedOption.attributes('disabled')).toBeDefined()
    expect(savedOption.text()).toBe(`${HANDLER_ALPHA} — one-shot task handler (saved, unavailable)`)
    const hint = normalizedText(wrapper.get('#media-task-handler-hint'))
    expect(hint).toContain('is saved for this model, but it is unavailable.')
    expect(hint).toContain(
      'No installed engine descriptor currently offers this one-shot task handler.',
    )
    // The saved overrides are retained on the working config even without a
    // descriptor to render them, so a later save does not silently drop them.
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
  })

  it('restores media task settings from a session draft and clears the draft after saving', async () => {
    configPayload = baseConfig()
    writeDraft('model-1', SERVING_ENGINE, {
      engine: SERVING_ENGINE,
      config: {
        engine: SERVING_ENGINE,
        engines: {
          [SERVING_ENGINE]: { temperature: 0.7 },
          [SECOND_SERVING_ENGINE]: { temperature: 0.5 },
        },
        temperature: 0.7,
        media_task_handler: HANDLER_ALPHA,
        media_task_presets: { [KIND_ALPHA]: 'preset_soft' },
        media_task_gpu_profiles: { [KIND_BETA]: 'profile_pair' },
      },
      activeParamKeys: ['temperature'],
    })

    const wrapper = mountView()
    await settleView(wrapper)
    await vi.waitFor(() => expect(wrapper.text()).toContain('Restore draft'))
    await wrapper.get('button[data-label="Restore draft"]').trigger('click')
    await flushPromises()

    expect(wrapper.vm.hasUnsavedChanges).toBe(true)
    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_ALPHA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_soft')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_BETA}`)).toBe('profile_pair')

    await save(wrapper)
    const payload = lastPutPayload()
    expect(payload.media_task_handler).toBe(HANDLER_ALPHA)
    expect(payload.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_soft' })
    expect(payload.media_task_gpu_profiles).toEqual({ [KIND_BETA]: 'profile_pair' })
    expect(readDraft('model-1', SERVING_ENGINE)).toBeNull()
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
  })

  it('discards a media task draft without changing the saved configuration', async () => {
    configPayload = baseConfig()
    writeDraft('model-1', SERVING_ENGINE, {
      engine: SERVING_ENGINE,
      config: {
        engine: SERVING_ENGINE,
        engines: { [SERVING_ENGINE]: { temperature: 0.7 } },
        temperature: 0.7,
        media_task_handler: HANDLER_ALPHA,
        media_task_presets: { [KIND_ALPHA]: 'preset_soft' },
        media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_small' },
      },
      activeParamKeys: ['temperature'],
    })

    const wrapper = mountView()
    await settleView(wrapper)
    await vi.waitFor(() => expect(wrapper.text()).toContain('Discard draft'))
    await wrapper.get('button[data-label="Discard draft"]').trigger('click')
    await flushPromises()

    expect(selectValue(wrapper, 'media-task-handler')).toBe('')
    expect(wrapper.vm.config).not.toHaveProperty('media_task_handler')
    expect(readDraft('model-1', SERVING_ENGINE)).toBeNull()
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)
  })

  it('preserves media task keys when the serving engine uses the audio config panel', async () => {
    const audioEngine = AUDIO_ENGINE_IDS[0]
    engineDescriptors.push({
      id: audioEngine,
      label: 'Fixture audio engine',
      runnable: true,
      enabled: true,
      installed_versions: 1,
    })
    storeQuantization.compatible_engines = [audioEngine]
    configPayload = {
      engine: audioEngine,
      engines: {
        [audioEngine]: { family: 'fixture_family', task: 'tts', mode: 'offline', backend: 'cpu' },
      },
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_ALPHA]: 'preset_crisp' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_wide' },
    }
    paramRegistryPayload = emptyRegistry()

    const wrapper = mountView()
    await settleView(wrapper)

    expect(wrapper.vm.config.engine).toBe(audioEngine)
    expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_ALPHA)
    expect(wrapper.vm.config.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(wrapper.vm.config.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_ALPHA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_ALPHA}`)).toBe('preset_crisp')

    await save(wrapper)
    const payload = lastPutPayload()
    expect(payload.engine).toBe(audioEngine)
    expect(payload.media_task_handler).toBe(HANDLER_ALPHA)
    expect(payload.media_task_presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(payload.media_task_gpu_profiles).toEqual({ [KIND_ALPHA]: 'profile_wide' })
    expect(payload.engines[audioEngine]).not.toHaveProperty('media_task_handler')
  })

  it('carries media task settings through template apply and save-template payloads', async () => {
    configPayload = baseConfig({
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_ALPHA]: 'preset_crisp' },
      media_task_gpu_profiles: { [KIND_ALPHA]: 'profile_wide' },
    })
    templatePayload = [
      {
        id: 'template-1',
        name: 'Fixture template',
        description: 'Fixture template description',
        engine_ids: [SERVING_ENGINE],
      },
    ]
    templateApplyConfig = baseConfig({
      media_task_handler: HANDLER_BETA,
      media_task_presets: { [KIND_BETA]: 'preset_short' },
      media_task_gpu_profiles: { [KIND_BETA]: 'profile_single' },
    })

    const wrapper = mountView()
    await settleView(wrapper)

    await wrapper.get('button[data-label="Templates"]').trigger('click')
    await flushPromises()
    expect(axios.get).toHaveBeenCalledWith('/api/model-config-templates')
    await wrapper.get('button[aria-label="Apply & save Fixture template"]').trigger('click')
    await flushPromises()
    await vi.waitFor(() => expect(wrapper.vm.config.media_task_handler).toBe(HANDLER_BETA))

    expect(selectValue(wrapper, 'media-task-handler')).toBe(HANDLER_BETA)
    expect(selectValue(wrapper, `media-task-preset-${KIND_BETA}`)).toBe('preset_short')
    expect(selectValue(wrapper, `media-task-gpu-profile-${KIND_BETA}`)).toBe('profile_single')
    expect(wrapper.vm.hasUnsavedChanges).toBe(false)

    await wrapper.get('button[data-label="Templates"]').trigger('click')
    await flushPromises()
    await wrapper.get('#tpl-name').setValue('Fixture saved template')
    const saveTemplate = wrapper
      .findAll('button')
      .find((button) => button.text() === 'Save template')
    expect(saveTemplate).toBeDefined()
    await saveTemplate.trigger('click')
    await flushPromises()

    const saveTemplateCall = vi
      .mocked(axios.post)
      .mock.calls.find(([url]) => url === '/api/models/model-1/config/save-template')
    expect(saveTemplateCall).toBeDefined()
    expect(saveTemplateCall[1].name).toBe('Fixture saved template')
    expect(saveTemplateCall[1].config.media_task_handler).toBe(HANDLER_BETA)
    expect(saveTemplateCall[1].config.media_task_presets).toEqual({ [KIND_BETA]: 'preset_short' })
    expect(saveTemplateCall[1].config.media_task_gpu_profiles).toEqual({
      [KIND_BETA]: 'profile_single',
    })
    expect(saveTemplateCall[1].config.engines[SERVING_ENGINE]).not.toHaveProperty(
      'media_task_handler',
    )
  })

  it('configures a task-generation model like a library model, with defaults and task routing', async () => {
    storeQuantization.format = 'safetensors'
    storeQuantization.compatible_engines = [HANDLER_ALPHA]
    storeQuantization.task_generation = {
      managed: true,
      engine_id: HANDLER_ALPHA,
      catalog_id: 'fixture_h3_video',
      preset_id: 'preset_motion',
      kind: KIND_BETA,
      task: 'text-to-video',
      model_path: '/models/motion',
      components: ['motion'],
      files: [{ destination: 'motion.bin', size: 10 }],
    }
    configPayload = {
      engine: HANDLER_ALPHA,
      engines: { [HANDLER_ALPHA]: {} },
      media_task_handler: HANDLER_ALPHA,
      media_task_presets: { [KIND_BETA]: 'preset_motion' },
      media_task_gpu_profiles: { [KIND_BETA]: 'profile_pair' },
      media_task_defaults: { aspect_ratio: '16:9', sol_vae: true },
      media_task_reference_limit: 2,
    }

    const wrapper = mountView()
    await settleView(wrapper)

    expect(wrapper.vm.pageTabs.map((tab) => tab.id)).toEqual(['overview', 'names'])
    expect(wrapper.vm.canStartModel).toBe(false)
    expect(wrapper.vm.startModelBlockedReason).toContain('Task-generation models')
    expect(wrapper.find('[data-testid="task-generation-config"]').exists()).toBe(true)
    expect(wrapper.text()).not.toContain('Media tasks')
    expect(selectValue(wrapper, 'taskgen-profile')).toBe('profile_pair')
    expect(selectValue(wrapper, 'taskgen-param-aspect_ratio')).toBe('16:9')

    await choose(wrapper, 'taskgen-param-aspect_ratio', '9:16')
    await choose(wrapper, 'taskgen-profile', 'profile_wide')
    expect(wrapper.vm.config.media_task_defaults.aspect_ratio).toBe('9:16')
    expect(wrapper.vm.config.media_task_gpu_profiles[KIND_BETA]).toBe('profile_wide')
    expect(wrapper.vm.hasUnsavedChanges).toBe(true)

    await save(wrapper)
    const payload = lastPutPayload()
    expect(payload.media_task_handler).toBe(HANDLER_ALPHA)
    expect(payload.media_task_presets).toEqual({ [KIND_BETA]: 'preset_motion' })
    expect(payload.media_task_gpu_profiles).toEqual({ [KIND_BETA]: 'profile_wide' })
    expect(payload.media_task_defaults).toEqual({ aspect_ratio: '9:16', sol_vae: true })
    expect(payload.media_task_reference_limit).toBe(2)
  })
})
