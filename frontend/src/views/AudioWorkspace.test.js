import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'

import { audioContractFixture, audioParamRegistryFixture } from '@/test-fixtures/audioContract'

const toastAdd = vi.fn()
const push = vi.fn()
const replace = vi.fn()
const fetchModels = vi.fn()
const fetchSystemStatus = vi.fn()
const fetchEngineDescriptors = vi.fn()
const getModelConfig = vi.fn()
const listReferenceAudio = vi.fn()
const startModel = vi.fn()
const runAudioTask = vi.fn()
const routeQuery = { model: undefined, tab: undefined }

vi.mock('vue-router', () => ({
  useRoute: () => ({ query: routeQuery }),
  useRouter: () => ({ push, replace }),
}))

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

const confirmRequire = vi.fn()
vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: (...args) => confirmRequire(...args) }),
}))

// Generic descriptor fixture: the workspace discovers the audio engine from
// `ui_kind` and renders whatever id/label the descriptor provides.
const AUDIO_ENGINE_ID = 'audio-engine'
const AUDIO_ENGINE = { id: AUDIO_ENGINE_ID, label: 'Audio Engine', ui_kind: 'audio', enabled: true }
let engineDescriptors = [AUDIO_ENGINE]
let systemStatus = { proxy_status: { healthy: true, port: 2000 } }
let audioQuantizations = []

vi.mock('@/stores/models', () => ({
  useModelStore: () => ({
    get allQuantizations() {
      return audioQuantizations
    },
    fetchModels: (...args) => fetchModels(...args),
    getModelConfig: (...args) => getModelConfig(...args),
    listReferenceAudio: (...args) => listReferenceAudio(...args),
    startModel: (...args) => startModel(...args),
  }),
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => ({
    get engineDescriptors() {
      return engineDescriptors
    },
    get systemStatus() {
      return systemStatus
    },
    fetchEngineDescriptors: (...args) => fetchEngineDescriptors(...args),
    fetchSystemStatus: (...args) => fetchSystemStatus(...args),
  }),
}))

vi.mock('@/composables/useAudioInferenceClient', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    runAudioTask: (...args) => runAudioTask(...args),
  }
})

import AudioWorkspace from './AudioWorkspace.vue'
import {
  AUDIO_CONTRACT_SCHEMA,
  audioContractPath,
  audioTaskRequestPath,
  resetAudioContract,
} from '@/composables/useAudioContract'

enableAutoUnmount(afterEach)

function makeAudioModels() {
  return [
    {
      id: 'audio/asr',
      display_name: 'ASR Demo',
      format: AUDIO_ENGINE_ID,
      is_active: true,
      config: { engine: AUDIO_ENGINE_ID },
    },
    {
      id: 'audio/ace',
      display_name: 'ACE-Step',
      format: AUDIO_ENGINE_ID,
      is_active: true,
      config: { engine: AUDIO_ENGINE_ID },
    },
    {
      id: 'audio/heartmula',
      display_name: 'HeartMuLa',
      format: AUDIO_ENGINE_ID,
      is_active: true,
      config: { engine: AUDIO_ENGINE_ID },
    },
    {
      id: 'audio/tts',
      display_name: 'TTS Demo',
      format: AUDIO_ENGINE_ID,
      is_active: true,
      config: { engine: AUDIO_ENGINE_ID },
    },
    {
      id: 'audio/sep',
      display_name: 'Demucs',
      format: AUDIO_ENGINE_ID,
      is_active: true,
      config: { engine: AUDIO_ENGINE_ID },
    },
  ]
}

const MUSIC_FIELDS = [
  { key: 'text', label: 'Prompt', type: 'textarea', nested: false, required: true },
  { key: 'lyrics', label: 'Lyrics', type: 'textarea', nested: false },
  { key: 'tags', label: 'Style tags', type: 'string', nested: true },
  { key: 'task_route', label: 'Route', type: 'string', nested: true },
]

let contractPayload
let contractFailure
let paramRegistryFor
let createObjectURL
let revokeObjectURL
let urlCounter

function jsonResponse(data) {
  return { ok: true, status: 200, json: async () => data }
}

function errorResponse(status, detail) {
  return { ok: false, status, json: async () => ({ detail }) }
}

function installFetchStub() {
  const fetchMock = vi.fn((input) => {
    const url = typeof input === 'string' ? input : input?.url || ''
    if (url === audioContractPath()) {
      return Promise.resolve(contractFailure || jsonResponse(contractPayload))
    }
    if (url.startsWith('/api/models/param-registry')) {
      const match = url.match(/[?&]model_id=([^&]+)/)
      const modelId = match ? decodeURIComponent(match[1]) : ''
      return Promise.resolve(jsonResponse(paramRegistryFor(modelId)))
    }
    throw new Error(`Unexpected fetch in AudioWorkspace test: ${url}`)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

const mountStubs = {
  Button: {
    props: ['label', 'icon', 'loading', 'disabled', 'text', 'severity', 'outlined', 'size'],
    emits: ['click'],
    template:
      '<button type="button" :data-label="label" :disabled="disabled" :aria-pressed="$attrs[`aria-pressed`]" @click="$emit(`click`)">{{ label }}</button>',
  },
  Tag: true,
  Select: {
    props: [
      'modelValue',
      'options',
      'optionLabel',
      'optionValue',
      'editable',
      'showClear',
      'placeholder',
    ],
    emits: ['update:modelValue'],
    template: `
      <select
        :value="modelValue ?? ''"
        @change="$emit('update:modelValue', $event.target.value)"
      >
        <option v-for="opt in (options || [])" :key="opt.value ?? opt" :value="opt.value ?? opt">
          {{ opt.label ?? opt }}
        </option>
      </select>
    `,
  },
  InputNumber: {
    props: ['modelValue', 'placeholder', 'inputId'],
    emits: ['update:modelValue'],
    template:
      '<input :id="inputId" class="duration-input" type="number" :value="modelValue ?? ``" :placeholder="placeholder" @input="$emit(`update:modelValue`, $event.target.value === `` ? null : Number($event.target.value))" />',
  },
  InputText: {
    props: ['modelValue', 'placeholder', 'class', 'id'],
    emits: ['update:modelValue'],
    template:
      '<input :id="id" class="param-input" :value="modelValue ?? ``" :placeholder="placeholder" @input="$emit(`update:modelValue`, $event.target.value)" />',
  },
  Textarea: {
    props: ['modelValue', 'id'],
    emits: ['update:modelValue'],
    template:
      '<textarea :id="id" :value="modelValue ?? ``" @input="$emit(`update:modelValue`, $event.target.value)" />',
  },
  Message: {
    props: ['severity', 'closable'],
    template: '<div class="message"><slot /></div>',
  },
  LoadingState: true,
  PageHeader: {
    props: ['title', 'description'],
    template:
      '<header class="page-header"><slot name="title"><h1 class="page-title">{{ title }}</h1></slot><p v-if="description" class="page-header__description">{{ description }}</p><slot name="meta" /><slot name="actions" /></header>',
  },
  EmptyState: {
    props: ['title', 'description', 'icon'],
    template: '<div class="empty-state"><h2>{{ title }}</h2><p>{{ description }}</p><slot /></div>',
  },
  RouterLink: true,
}

function mountWorkspace({ props = {} } = {}) {
  return mount(AudioWorkspace, {
    attachTo: document.body,
    props,
    global: {
      directives: { tooltip: () => {} },
      stubs: mountStubs,
    },
  })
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

function wavBase64(bytes = [0x52, 0x49, 0x46, 0x46]) {
  let binary = ''
  for (const byte of bytes) binary += String.fromCharCode(byte)
  return btoa(binary)
}

function abortableDeferred() {
  const gate = deferred()
  let signal = null
  return {
    gate,
    run: ({ signal: nextSignal }) => {
      signal = nextSignal
      nextSignal.addEventListener('abort', () => {
        const error = new Error('The operation was aborted.')
        error.name = 'AbortError'
        gate.reject(error)
      })
      return gate.promise
    },
    get signal() {
      return signal
    },
  }
}

describe('AudioWorkspace', () => {
  beforeEach(() => {
    routeQuery.model = undefined
    routeQuery.tab = undefined
    delete routeQuery.view
    engineDescriptors = [AUDIO_ENGINE]
    systemStatus = { proxy_status: { healthy: true, port: 2000 } }
    audioQuantizations = makeAudioModels()
    contractPayload = audioContractFixture()
    contractFailure = null
    paramRegistryFor = () => audioParamRegistryFixture({ workspace_request_fields: MUSIC_FIELDS })
    urlCounter = 0
    createObjectURL = vi.fn(() => `blob:test-${(urlCounter += 1)}`)
    revokeObjectURL = vi.fn()

    resetAudioContract()
    fetchModels.mockReset().mockResolvedValue(undefined)
    fetchSystemStatus.mockReset().mockResolvedValue(undefined)
    fetchEngineDescriptors.mockReset().mockImplementation(async () => engineDescriptors)
    getModelConfig.mockReset().mockResolvedValue({ task: 'tts', model_alias: 'demo' })
    listReferenceAudio.mockReset().mockResolvedValue([])
    startModel.mockReset()
    runAudioTask.mockReset()
    installFetchStub()
    vi.stubGlobal('URL', { createObjectURL, revokeObjectURL })
  })

  afterEach(() => {
    resetAudioContract()
    vi.unstubAllGlobals()
  })

  it('retains a visible retry action when the catalog or configuration cannot refresh', async () => {
    fetchModels.mockRejectedValue(new Error('offline'))
    getModelConfig.mockRejectedValue(new Error('configuration offline'))
    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Could not refresh audio models')
    expect(wrapper.text()).toContain('Could not load the model configuration')
    expect(wrapper.find('button[data-label="Retry configuration"]').exists()).toBe(true)
  })

  it('renders the generic Run task surface for speech and ASR task models', async () => {
    for (const [modelId, task] of [
      ['audio/tts', 'tts'],
      ['audio/asr', 'asr'],
    ]) {
      routeQuery.model = modelId
      getModelConfig.mockResolvedValue({ family: 'qwen3_asr', task, model_alias: 'demo' })
      const wrapper = mountWorkspace()
      await flushPromises()

      const tabLabels = wrapper.findAll('.section-tabs__tab').map((node) => node.text())
      expect(tabLabels).toEqual(['Run task'])
      expect(wrapper.find('#audio-speech-text').exists()).toBe(false)
      expect(wrapper.find('#audio-asr-file').exists()).toBe(false)
      expect(wrapper.find('#audio-task-text').exists()).toBe(true)
      wrapper.unmount()
    }
  })

  it('derives the tab from contract family routing when the config has no task', async () => {
    routeQuery.model = 'audio/asr'
    getModelConfig.mockResolvedValue({
      family: 'qwen3_asr',
      model_alias: 'asr-demo',
    })

    const wrapper = mountWorkspace()
    await flushPromises()

    const tabLabels = wrapper.findAll('.section-tabs__tab').map((node) => node.text())
    expect(tabLabels).toEqual(['Run task'])
  })

  it('keeps the schema-driven Design form for a vdes task', async () => {
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({
      family: 'omnivoice',
      task: 'vdes',
      model_alias: 'design-demo',
    })
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'text', label: 'Design prompt', type: 'string', nested: false, required: true },
        ],
      })

    const wrapper = mountWorkspace()
    await flushPromises()

    const tabLabels = wrapper.findAll('.section-tabs__tab').map((node) => node.text())
    expect(tabLabels).toEqual(['Design'])
    expect(wrapper.find('#audio-task-text').exists()).toBe(true)
  })

  it('shows playable music result with download after generate', async () => {
    routeQuery.model = 'audio/ace'
    routeQuery.tab = 'music'
    getModelConfig.mockResolvedValue({
      family: 'ace_step',
      task: 'gen',
      model_alias: 'ace-demo',
      task_defaults: { options: { task_route: 'text2music' } },
    })
    runAudioTask.mockResolvedValue({
      audio: wavBase64(),
      sample_rate: 48000,
      channels: 2,
      timing: { wall_ms: 12, rtf: 0.5 },
    })

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Music')
    expect(wrapper.text()).toContain('Style tags')
    const prompt = wrapper.find('textarea')
    await prompt.setValue('lofi beat')
    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()

    expect(runAudioTask).toHaveBeenCalledWith({
      modelId: 'ace-demo',
      task: 'gen',
      input: expect.objectContaining({
        text: 'lofi beat',
        options: expect.objectContaining({ task_route: 'text2music' }),
      }),
      signal: expect.any(AbortSignal),
    })
    expect(runAudioTask.mock.calls[0][0]).not.toHaveProperty('proxyPort')
    expect(wrapper.find('audio.audio-player').exists()).toBe(true)
    expect(wrapper.find('audio.audio-player').attributes('src')).toBe('blob:test-1')
    expect(wrapper.find('button[data-label="Download WAV"]').exists()).toBe(true)
    expect(wrapper.text()).toContain('wall_ms')
    expect(wrapper.text()).not.toContain(wavBase64())
  })

  it('sends HeartMuLa style tags from the music form', async () => {
    routeQuery.model = 'audio/heartmula'
    routeQuery.tab = 'music'
    getModelConfig.mockResolvedValue({
      family: 'heartmula',
      task: 'gen',
      model_alias: 'heartmula-demo',
      task_defaults: { options: { tags: 'piano,happy' } },
    })
    runAudioTask.mockResolvedValue({ audio: wavBase64(), sample_rate: 48000, channels: 2 })

    const wrapper = mountWorkspace()
    await flushPromises()

    const textareas = wrapper.findAll('textarea')
    await textareas[0].setValue('summer night')
    await textareas[1].setValue('[verse]\nhello')
    const tagsInput = wrapper.find('input.param-input')
    expect(tagsInput.element.value).toBe('piano,happy')
    await tagsInput.setValue('pop, bright, drums')
    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()

    expect(runAudioTask).toHaveBeenCalledWith(
      expect.objectContaining({
        modelId: 'heartmula-demo',
        task: 'gen',
        input: expect.objectContaining({
          text: 'summer night',
          lyrics: '[verse]\nhello',
          options: expect.objectContaining({ tags: 'pop, bright, drums' }),
        }),
      }),
    )
  })

  it('renders separation stems as multiple players', async () => {
    routeQuery.model = 'audio/sep'
    routeQuery.tab = 'separate'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'audio', label: 'Audio', type: 'string', nested: false, required: true },
        ],
      })
    getModelConfig.mockResolvedValue({
      family: 'htdemucs',
      task: 'sep',
      model_alias: 'sep-demo',
    })
    listReferenceAudio.mockResolvedValue([{ path: '/data/mix.wav', display_path: 'mix.wav' }])
    const b64 = wavBase64()
    runAudioTask.mockResolvedValue({
      named_audio_outputs: [
        { id: 'drums', audio: b64, sample_rate: 44100, channels: 2 },
        { id: 'vocals', audio: b64, sample_rate: 44100, channels: 2 },
      ],
      timing: { wall_ms: 9 },
    })

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Separate')
    await wrapper.find('#audio-task-audio').setValue('/data/mix.wav')
    await wrapper.find('button[data-label="Separate"]').trigger('click')
    await flushPromises()

    expect(runAudioTask).toHaveBeenCalledWith({
      modelId: 'sep-demo',
      task: 'sep',
      input: { audio: '/data/mix.wav' },
      signal: expect.any(AbortSignal),
    })
    expect(wrapper.findAll('audio.audio-player')).toHaveLength(2)
    expect(wrapper.text()).toContain('drums')
    expect(wrapper.text()).toContain('vocals')
  })

  it('disables generic inference when the engine publishes no request schema', async () => {
    routeQuery.model = 'audio/ace'
    paramRegistryFor = () => audioParamRegistryFixture({ workspace_request_fields: [] })
    getModelConfig.mockResolvedValue({ task: 'music', model_alias: 'future' })
    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('has not provided request fields')
    expect(wrapper.find('button[data-label="Generate"]').element.disabled).toBe(true)
    expect(runAudioTask).not.toHaveBeenCalled()
  })

  it('uses a new engine schema without adding music or conversion fields', async () => {
    routeQuery.model = 'audio/ace'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          {
            key: 'source_audio',
            label: 'Source clip',
            type: 'string',
            required: true,
            nested: false,
          },
          { key: 'variation', label: 'Variation', type: 'float', default: 0, nested: true },
          { key: 'sample', label: 'Sample', type: 'bool', default: false, nested: true },
        ],
      })
    getModelConfig.mockResolvedValue({
      task: 'future_task',
      model_alias: 'future',
      task_defaults: { lyrics: 'stale', options: { obsolete: 123 } },
    })
    runAudioTask.mockResolvedValue({ text: 'done' })
    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).not.toContain('Style tags')
    expect(wrapper.find('button[data-label="Run task"]').element.disabled).toBe(true)
    await wrapper.find('#audio-task-source_audio').setValue('/new.wav')
    await wrapper.find('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    expect(runAudioTask).toHaveBeenCalledWith({
      modelId: 'future',
      task: 'future_task',
      input: { source_audio: '/new.wav', options: { variation: 0, sample: false } },
      signal: expect.any(AbortSignal),
    })
  })

  it('ignores a stale specialized policy and keeps the generic task surface', async () => {
    routeQuery.model = 'audio/tts'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        api_endpoint: '/v1/audio/speech',
        request_defaults_key: 'speech_defaults',
        request_policy: {
          operation_id: 'speech',
          api_endpoint: '/v1/audio/speech',
          body_shape: 'openai-json',
        },
        workspace_request_fields: [
          { key: 'text', label: 'Engine text', type: 'string', nested: false },
        ],
      })
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'future' })
    const wrapper = mountWorkspace()
    await flushPromises()

    expect(audioTaskRequestPath('tts')).toBe('/v1/tasks/run')
    const tabLabels = wrapper.findAll('.section-tabs__tab').map((node) => node.text())
    expect(tabLabels).toEqual(['Run task'])
    expect(wrapper.find('#audio-task-text').exists()).toBe(true)
    expect(wrapper.find('#audio-speech-text').exists()).toBe(false)
  })

  it('resets fields owned by the previous voice preset when switching presets', async () => {
    routeQuery.model = 'audio/tts'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        api_endpoint: '/v1/audio/speech',
        request_defaults_key: 'speech_defaults',
        workspace_request_fields: [
          { key: 'text', label: 'Text', type: 'string', nested: false, required: true },
          { key: 'voice_ref', label: 'Reference audio', type: 'string', nested: false },
          { key: 'reference_text', label: 'Reference text', type: 'string', nested: false },
          { key: 'voice_id', label: 'Voice id', type: 'string', nested: false },
        ],
      })
    getModelConfig.mockResolvedValue({
      task: 'tts',
      model_alias: 'demo',
      speech_defaults: {},
      default_voice_preset: 'reference',
      voice_presets: {
        reference: { voice_ref: '/data/ref.wav', reference_text: 'previous transcript' },
        identity: { voice_id: 'M1' },
      },
    })
    runAudioTask.mockResolvedValue({ audio: wavBase64(), sample_rate: 24000, channels: 1 })
    const wrapper = mountWorkspace()
    await flushPromises()

    const presetSelect = wrapper
      .findAll('select')
      .find((select) =>
        select.findAll('option').some((option) => option.attributes('value') === 'reference'),
      )
    expect(presetSelect).toBeTruthy()
    await presetSelect.setValue('identity')
    await wrapper.get('#audio-task-text').setValue('hello')
    await wrapper.find('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    const input = runAudioTask.mock.calls[0][0].input
    expect(input.voice_id).toBe('M1')
    expect(input.voice_ref).toBeUndefined()
    expect(input.reference_text).toBeUndefined()
    expect(input.text).toBe('hello')
  })

  it('forwards a preset-owned voice id even when the engine schema omits that field', async () => {
    routeQuery.model = 'audio/tts'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'text', label: 'Text', type: 'textarea', nested: false, required: true },
          { key: 'voice_ref', label: 'Voice ref', type: 'string', nested: false },
        ],
      })
    getModelConfig.mockResolvedValue({
      task: 'tts',
      model_alias: 'demo',
      speech_defaults: {},
      default_voice_preset: 'alba',
      voice_presets: { alba: { voice_id: 'alba' } },
    })
    runAudioTask.mockResolvedValue({ audio: wavBase64(), sample_rate: 24000, channels: 1 })
    const wrapper = mountWorkspace()
    await flushPromises()

    await wrapper.get('#audio-task-text').setValue('hello')
    await wrapper.find('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    const input = runAudioTask.mock.calls[0][0].input
    expect(input).toEqual({ text: 'hello', voice_id: 'alba' })
  })

  it('rejects invalid JSON drafts and submits an object JSON value', async () => {
    routeQuery.model = 'audio/tts'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'payload', label: 'Payload', type: 'json', nested: false, required: true },
        ],
      })
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'json-demo' })
    runAudioTask.mockResolvedValue({ text: 'done' })

    const wrapper = mountWorkspace()
    await flushPromises()
    const payload = wrapper.get('#audio-task-payload')
    const runButton = () => wrapper.get('button[data-label="Run task"]')
    const invalidDrafts = [
      ['{"payload":', 'Payload contains invalid JSON.'],
      ['42', 'Payload must be a JSON object.'],
      ['[1, 2]', 'Payload must be a JSON object.'],
      ['"text"', 'Payload must be a JSON object.'],
    ]

    for (const [draft, message] of invalidDrafts) {
      await payload.setValue(draft)
      expect(runButton().element.disabled).toBe(true)
      expect(wrapper.text()).toContain(message)
    }

    await payload.setValue('{\n  "enabled": true,\n  "count": 2\n}')
    expect(runButton().element.disabled).toBe(false)
    await runButton().trigger('click')
    await flushPromises()

    expect(runAudioTask).toHaveBeenCalledWith(
      expect.objectContaining({ input: { payload: { enabled: true, count: 2 } } }),
    )
  })

  it('omits whitespace-only optional JSON drafts without a parse error', async () => {
    routeQuery.model = 'audio/tts'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'text', label: 'Text', type: 'textarea', nested: false, required: true },
          { key: 'payload', label: 'Payload', type: 'json', nested: false, required: false },
        ],
      })
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'optional-json-demo' })
    runAudioTask.mockResolvedValue({ text: 'done' })

    const wrapper = mountWorkspace()
    await flushPromises()
    await wrapper.get('#audio-task-text').setValue('hello')
    await wrapper.get('#audio-task-payload').setValue(' \n\t ')
    await wrapper.get('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    expect(runAudioTask).toHaveBeenCalledWith(expect.objectContaining({ input: { text: 'hello' } }))
    expect(runAudioTask.mock.calls[0][0].input).not.toHaveProperty('payload')
    expect(wrapper.text()).not.toContain('Payload contains invalid JSON')
  })

  it('preserves text task results exactly in the transcript', async () => {
    routeQuery.model = 'audio/tts'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'text', label: 'Text', type: 'textarea', nested: false, required: true },
        ],
      })
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'transcript-demo' })
    const transcript = '\n  transcript text  \n    indented line\n'
    runAudioTask.mockResolvedValue(transcript)

    const wrapper = mountWorkspace()
    await flushPromises()
    await wrapper.get('#audio-task-text').setValue('hello')
    await wrapper.get('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    expect(wrapper.get('.audio-transcript').element.textContent).toBe(transcript)
  })

  it('cancels an in-flight generic task run', async () => {
    routeQuery.model = 'audio/ace'
    routeQuery.tab = 'music'
    getModelConfig.mockResolvedValue({ task: 'gen', model_alias: 'ace-demo' })
    const run = abortableDeferred()
    runAudioTask.mockImplementation(run.run)

    const wrapper = mountWorkspace()
    await flushPromises()
    await wrapper.find('textarea').setValue('lofi beat')
    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()

    await wrapper.find('button[data-label="Cancel"]').trigger('click')
    await flushPromises()

    expect(run.signal.aborted).toBe(true)
    expect(runAudioTask).toHaveBeenCalledTimes(1)
    expect(wrapper.find('audio.audio-player').exists()).toBe(false)
  })

  it('ignores a late task result after unmount', async () => {
    routeQuery.model = 'audio/ace'
    getModelConfig.mockResolvedValue({ task: 'gen', model_alias: 'ace-demo' })
    const gate = deferred()
    runAudioTask.mockImplementation(() => gate.promise)

    const wrapper = mountWorkspace()
    await flushPromises()
    await wrapper.find('textarea').setValue('lofi beat')
    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()

    wrapper.unmount()
    gate.resolve({ audio: wavBase64() })
    await flushPromises()

    expect(createObjectURL).not.toHaveBeenCalled()
  })

  it('revokes object URLs when a result is replaced and on unmount', async () => {
    routeQuery.model = 'audio/ace'
    getModelConfig.mockResolvedValue({ task: 'gen', model_alias: 'ace-demo' })
    runAudioTask.mockResolvedValue({ audio: wavBase64() })

    const wrapper = mountWorkspace()
    await flushPromises()
    await wrapper.find('textarea').setValue('lofi beat')
    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()
    expect(createObjectURL).toHaveBeenCalledTimes(1)

    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()
    expect(createObjectURL).toHaveBeenCalledTimes(2)
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:test-1')

    wrapper.unmount()
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:test-2')
  })

  it('renders engine version, collapsible drift warnings, and a non-blocking compatibility hint', async () => {
    contractPayload = audioContractFixture({
      engine_version: 'v0.9.7',
      drift_warnings: [
        'Engine advertises an endpoint Studio has no operation for: /v1/future/route',
      ],
      validated_through: 'v0.9.5',
    })
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.get('[data-testid="audio-engine-version"]').text()).toContain('v0.9.7')
    const drift = wrapper.get('.contract-drift')
    expect(drift.attributes('role')).toBe('status')
    expect(drift.get('summary').text()).toContain('Engine contract drift (1)')
    expect(drift.text()).toContain('/v1/future/route')
    expect(wrapper.text()).toContain('newer than the contract Studio validated')
    expect(wrapper.text()).toContain('v0.9.5')
  })

  it('shows the engine-disabled state instead of the model search CTA', async () => {
    engineDescriptors = [{ ...AUDIO_ENGINE, enabled: false }]
    audioQuantizations = []

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Audio Engine is disabled')
    expect(wrapper.text()).toContain('server setting')
    expect(wrapper.find('button[data-label="Search models"]').exists()).toBe(false)
    expect(wrapper.find('button[data-label="Open Engines"]').exists()).toBe(true)
  })

  it('shows a needs-setup state when the engine descriptor is missing', async () => {
    engineDescriptors = []
    audioQuantizations = []

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Audio engine unavailable')
    expect(wrapper.find('button[data-label="Search models"]').exists()).toBe(false)
    expect(wrapper.find('button[data-label="Open Engines"]').exists()).toBe(true)
  })

  it('renders a 409 contract failure without claiming the workspace can run', async () => {
    contractFailure = errorResponse(409, 'No composed audio contract is available.')
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('No composed audio contract is available')
    expect(wrapper.find('button[data-label="Retry capabilities"]').exists()).toBe(true)
    expect(wrapper.find('button[data-label="Run task"]').element.disabled).toBe(true)
  })

  it('renders a v0 contract as an explicit schema mismatch', async () => {
    const legacySchema = AUDIO_CONTRACT_SCHEMA.replace('/v1', '/v0')
    contractPayload = { ...audioContractFixture(), schema: legacySchema }
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.text()).toContain('Audio contract schema mismatch')
    expect(wrapper.text()).toContain(legacySchema)
    expect(wrapper.text()).toContain(AUDIO_CONTRACT_SCHEMA)
  })

  it('renders the shared page header, model context, and the generic task tab', async () => {
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })

    const wrapper = mountWorkspace()
    await flushPromises()

    const header = wrapper.get('.page-header')
    expect(header.get('h1').text()).toBe('Audio')
    expect(header.get('.page-header__description').text()).toContain('audio model')

    const modelContext = wrapper
      .findAll('.page-section')
      .find((node) => node.text().includes('Model context'))
    expect(modelContext).toBeTruthy()

    const tablist = wrapper.get('[role="tablist"]')
    expect(tablist.attributes('aria-label')).toBe('Audio tasks')
    expect(tablist.classes()).toContain('section-tabs--pills')
    const tabs = wrapper.findAll('[role="tab"]')
    expect(tabs).toHaveLength(1)
    expect(tabs[0].text()).toBe('Run task')
    expect(tabs[0].attributes('aria-selected')).toBe('true')
    expect(tabs[0].attributes('aria-controls')).toBe('audio-panel-task')

    const panel = wrapper.get('#audio-panel-task')
    expect(panel.get('h2').text()).toBe('Run task')
  })

  it('wires tab aria-controls to the rendered panel and announces results', async () => {
    routeQuery.model = 'audio/ace'
    getModelConfig.mockResolvedValue({ task: 'gen', model_alias: 'ace-demo' })
    const gate = deferred()
    runAudioTask.mockImplementation(() => gate.promise)

    const wrapper = mountWorkspace()
    await flushPromises()

    const tab = wrapper.get('[role="tab"]')
    const controls = tab.attributes('aria-controls')
    expect(controls).toBe('audio-panel-music')
    expect(document.getElementById(controls)).not.toBeNull()
    const panel = document.getElementById(controls)
    expect(panel.getAttribute('role')).toBe('tabpanel')
    expect(panel.getAttribute('aria-labelledby')).toBe('audio-tab-music')

    const resultRegion = wrapper.get('.audio-result-region')
    expect(resultRegion.attributes('role')).toBe('status')
    expect(resultRegion.attributes('aria-live')).toBe('polite')

    await wrapper.find('textarea').setValue('lofi beat')
    await wrapper.find('button[data-label="Generate"]').trigger('click')
    await flushPromises()
    expect(resultRegion.attributes('aria-busy')).toBe('true')

    gate.resolve({ audio: wavBase64() })
    await flushPromises()
    expect(resultRegion.attributes('aria-busy')).toBe('false')
  })

  it('confirms and retries a start withheld by unresolved prior work', async () => {
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })
    const tts = audioQuantizations.find((quantization) => quantization.id === 'audio/tts')
    tts.is_active = false
    startModel
      .mockReset()
      .mockRejectedValueOnce({
        response: {
          data: {
            detail: {
              code: 'ACTION_RETRY_WITHHELD',
              operation_id: 'start-unknown',
              state_token: 'tok-1',
              message:
                'Prior work may already have happened. Confirm this operation and its current state before trying again.',
            },
          },
        },
      })
      .mockResolvedValue({ model: 'tts-demo', state: 'loading' })
    confirmRequire.mockReset().mockImplementation((options) => options.accept())

    const wrapper = mountWorkspace()
    await flushPromises()

    expect(wrapper.get('.state-banner--warning').text()).toContain(
      'Start this model and wait for a verified running state',
    )
    await wrapper.find('button[data-label="Start"]').trigger('click')
    await flushPromises()

    expect(startModel).toHaveBeenCalledTimes(2)
    expect(startModel).toHaveBeenNthCalledWith(1, 'audio/tts', null)
    expect(startModel).toHaveBeenNthCalledWith(2, 'audio/tts', {
      confirm_operation_id: 'start-unknown',
      confirm_state: 'tok-1',
    })
    expect(confirmRequire).toHaveBeenCalledWith(
      expect.objectContaining({ header: 'Confirm model start' }),
    )
    expect(toastAdd).not.toHaveBeenCalledWith(expect.objectContaining({ summary: 'Start failed' }))
  })

  it('renders an embedded section heading without page padding while keeping actions and meta', async () => {
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })

    const wrapper = mountWorkspace({ props: { embedded: true } })
    await flushPromises()

    const root = wrapper.get('.audio-workspace')
    expect(root.classes()).toContain('audio-workspace--embedded')
    expect(root.classes()).not.toContain('page-shell')
    expect(wrapper.find('h1').exists()).toBe(false)
    const header = wrapper.get('.page-header')
    expect(header.get('h2').text()).toBe('Audio')
    expect(header.get('.page-header__description').text()).toContain('saved to Gallery')
    expect(wrapper.find('button[aria-label="Refresh audio models"]').exists()).toBe(true)
    expect(wrapper.find('button[data-label="Configure"]').exists()).toBe(true)
    expect(wrapper.findAll('tag-stub').map((tag) => tag.attributes('value'))).toContain(
      'Inference proxy ready',
    )
  })

  it('keeps the hub view query when it writes the selected model and tab', async () => {
    routeQuery.view = 'audio'

    const wrapper = mountWorkspace({ props: { embedded: true } })
    await flushPromises()

    expect(replace).toHaveBeenCalledWith({
      query: expect.objectContaining({
        view: 'audio',
        model: 'audio/asr',
        tab: 'task',
      }),
    })
    expect(wrapper.find('[data-testid="audio-engine-version"]').exists()).toBe(true)
  })

  it('emits the completed task result with request and model metadata for gallery persistence', async () => {
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })
    runAudioTask.mockResolvedValue({
      audio: wavBase64(),
      sample_rate: 24000,
      channels: 1,
      timing: { wall_ms: 5 },
    })

    const wrapper = mountWorkspace()
    await flushPromises()

    await wrapper.find('textarea').setValue('Hello there')
    await wrapper.find('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    const events = wrapper.emitted('result')
    expect(events).toHaveLength(1)
    const payload = events[0][0]
    expect(payload).toMatchObject({
      model_id: 'audio/tts',
      model_label: 'TTS Demo',
      task: 'tts',
      task_label: 'Speech',
      input: { text: 'Hello there' },
    })
    expect(payload.meta).toMatchObject({ sample_rate: 24000, channels: 1 })
    expect(payload.clips).toHaveLength(1)
    expect(payload.clips[0]).toMatchObject({
      filename: 'audio.wav',
      label: 'Speech',
      sample_rate: 24000,
      channels: 1,
    })
    expect(payload.clips[0].blob).toBeInstanceOf(Blob)
    expect(payload.clips[0].blob.size).toBe(4)
    expect(wrapper.find('audio.audio-player').exists()).toBe(true)
  })

  it('emits one labelled clip per named output for multi-output tasks', async () => {
    routeQuery.model = 'audio/sep'
    routeQuery.tab = 'separate'
    paramRegistryFor = () =>
      audioParamRegistryFixture({
        workspace_request_fields: [
          { key: 'audio', label: 'Audio', type: 'string', nested: false, required: true },
        ],
      })
    getModelConfig.mockResolvedValue({
      family: 'htdemucs',
      task: 'sep',
      model_alias: 'sep-demo',
    })
    const b64 = wavBase64()
    runAudioTask.mockResolvedValue({
      named_audio_outputs: [
        { id: 'drums', audio: b64, sample_rate: 44100, channels: 2 },
        { id: 'vocals', audio: b64, sample_rate: 44100, channels: 2 },
      ],
      timing: { wall_ms: 9 },
    })

    const wrapper = mountWorkspace()
    await flushPromises()

    await wrapper.find('#audio-task-audio').setValue('/data/mix.wav')
    await wrapper.find('button[data-label="Separate"]').trigger('click')
    await flushPromises()

    const payload = wrapper.emitted('result')[0][0]
    expect(payload.model_id).toBe('audio/sep')
    expect(payload.model_label).toBe('Demucs')
    expect(payload.task).toBe('sep')
    expect(payload.task_label).toBe('Separate')
    expect(payload.clips.map((clip) => clip.label)).toEqual(['drums', 'vocals'])
    expect(payload.clips.map((clip) => clip.filename)).toEqual(['drums.wav', 'vocals.wav'])
    expect(payload.clips[0]).toMatchObject({ sample_rate: 44100, channels: 2 })
  })

  it('does not emit a result event when the task fails', async () => {
    routeQuery.model = 'audio/tts'
    getModelConfig.mockResolvedValue({ task: 'tts', model_alias: 'tts-demo' })
    runAudioTask.mockRejectedValue(new Error('Task failed upstream'))

    const wrapper = mountWorkspace()
    await flushPromises()

    await wrapper.find('textarea').setValue('Hello there')
    await wrapper.find('button[data-label="Run task"]').trigger('click')
    await flushPromises()

    expect(wrapper.emitted('result')).toBeUndefined()
    expect(wrapper.text()).toContain('Task failed upstream')
  })
})
