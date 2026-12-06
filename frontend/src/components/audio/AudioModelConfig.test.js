import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { enableAutoUnmount, mount, flushPromises } from '@vue/test-utils'

const toastAdd = vi.fn()
const listReferenceAudio = vi.fn()
const uploadReferenceAudio = vi.fn()
const deleteReferenceAudio = vi.fn()
const listCommunityVoices = vi.fn()
const installCommunityVoices = vi.fn()
const removeCommunityVoices = vi.fn()
const scanEngineParams = vi.fn()
const confirmRequire = vi.fn()

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: (...args) => confirmRequire(...args) }),
}))

vi.mock('@/stores/models', () => ({
  useModelStore: () => ({
    listReferenceAudio,
    uploadReferenceAudio,
    deleteReferenceAudio,
    listCommunityVoices,
    installCommunityVoices,
    removeCommunityVoices,
  }),
}))

vi.mock('@/stores/engines', () => ({
  useEnginesStore: () => ({
    scanEngineParams,
  }),
}))

vi.mock('@/composables/useAudioContract', async (importOriginal) => ({
  ...(await importOriginal()),
  fetchAudioContract: vi.fn().mockResolvedValue({ operations: [] }),
}))

import AudioModelConfig from './AudioModelConfig.vue'
import {
  AUDIO_CONTRACT_SCHEMA,
  audioContractError,
  audioContractLoaded,
  audioContractSchemaMismatch,
  audioContractStatus,
  resetAudioContract,
} from '@/composables/useAudioContract'

enableAutoUnmount(afterEach)

// No emits:['click'] so parent @click falls through as a native listener.
const buttonStub = {
  props: ['label', 'icon', 'text', 'severity', 'loading', 'outlined', 'rounded'],
  template: '<button :data-label="label" :aria-label="$attrs[`aria-label`]">{{ label }}</button>',
}

const textInputStub = {
  props: ['modelValue', 'placeholder'],
  emits: ['update:modelValue'],
  template:
    '<input :value="modelValue ?? ``" :placeholder="placeholder" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

const textareaStub = {
  props: ['modelValue', 'readonly', 'rows'],
  emits: ['update:modelValue'],
  template:
    '<textarea :value="modelValue ?? ``" :readonly="readonly" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

function selectStub(name = 'select') {
  return {
    props: ['modelValue', 'options', 'placeholder', 'editable', 'showClear'],
    emits: ['update:modelValue'],
    template: `<${name} :value="modelValue ?? ''" @change="$emit('update:modelValue', $event.target.value)">
      <option value=""></option>
      <option v-for="opt in options || []" :key="opt.value ?? opt" :value="opt.value ?? opt">{{ opt.label ?? opt }}</option>
    </${name}>`,
  }
}

function makeProps(overrides = {}) {
  const { config, paramRegistry, ...rest } = overrides
  return {
    config: {
      engine: 'audio_cpp',
      family: 'omnivoice',
      task: 'tts',
      voice_presets: {
        assistant: { voice_ref: '', reference_text: '' },
      },
      default_voice_preset: 'assistant',
      ...config,
    },
    paramRegistry: {
      sections: [],
      scan_error: null,
      scan_pending: false,
      task_profile: {
        label: 'OmniVoice',
        workflows: ['clone'],
        summary: 'Clone from reference audio.',
      },
      request_field_groups: [],
      request_defaults_key: 'speech_defaults',
      api_endpoint: '/v1/audio/speech',
      instructions_policy: 'soft_tags',
      supports_voice_presets: true,
      voice_preset_field_defs: [
        { key: 'voice_ref', label: 'Reference audio (WAV)', type: 'path' },
        { key: 'reference_text', label: 'Reference transcript', type: 'textarea' },
      ],
      ...paramRegistry,
    },
    stableModelId: 'audio-demo',
    modelId: 'audio/demo',
    ...rest,
  }
}

function mountComponent(overrides = {}) {
  return mount(AudioModelConfig, {
    props: makeProps(overrides),
    global: {
      directives: {
        tooltip: (el, binding) => {
          el.setAttribute('data-tooltip', String(binding.value || ''))
        },
      },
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
        Select: selectStub(),
        Message: { template: '<div><slot /></div>' },
        Textarea: textareaStub,
        AudioParamField: { template: '<div class="audio-param-field-stub" />' },
      },
    },
  })
}

const libraryItem = {
  path: '/app/data/models/audio-cpp/reference-audio/audio-demo/refs/voice.wav',
  relative_path: 'refs/voice.wav',
  display_path: 'refs/voice.wav',
  filename: 'voice.wav',
  size_bytes: 2048,
  used_by: ['voice_presets.assistant.voice_ref'],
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

function holdReferenceAudioLoads() {
  const gates = []
  listReferenceAudio.mockImplementation(
    () =>
      new Promise((resolve, reject) => {
        gates.push({ resolve, reject })
      }),
  )
  return gates
}

async function openAssetsTab(wrapper) {
  const tab = wrapper.findAll('button').find((button) => button.text().includes('Assets'))
  if (!tab) {
    throw new Error('Assets tab button not found')
  }
  await tab.trigger('click')
  await vi.waitFor(() => {
    const panel = wrapper.get('#audio-config-panel-assets')
    if (!panel.isVisible()) throw new Error('assets tab is not visible')
    if (wrapper.text().includes('Loading reference audio')) {
      throw new Error('reference audio is still loading')
    }
    wrapper.get('input[type="file"]')
  })
}

// Vue drops a DOM event whose timestamp is not newer than the listener's
// attach time. Attaching that listener under a future fake clock, then
// restoring real time, makes wrapper.trigger() invoke nothing.
async function dispatchChange(element) {
  const event = new Event('change', { bubbles: true })
  event._vts = Number.MAX_SAFE_INTEGER
  element.dispatchEvent(event)
  await flushPromises()
}

async function selectReferenceAudioFile(wrapper, file) {
  const input = wrapper.get('input[type="file"]')
  Object.defineProperty(input.element, 'files', {
    configurable: true,
    value: [file],
  })
  if (input.element.files?.[0] !== file) {
    throw new Error('reference audio input did not retain the selected file')
  }
  await dispatchChange(input.element)
}

async function openRuntimeTab(wrapper) {
  const tab = wrapper.findAll('button').find((button) => button.text().includes('Runtime'))
  if (!tab) {
    throw new Error('Runtime tab button not found')
  }
  await tab.trigger('click')
  await flushPromises()
}

async function openDefaultsTab(wrapper) {
  const tab = wrapper.findAll('button').find((button) => button.text().includes('Defaults'))
  if (!tab) {
    throw new Error('Defaults tab button not found')
  }
  await tab.trigger('click')
  await flushPromises()
}

describe('AudioModelConfig reference audio', () => {
  beforeEach(() => {
    resetAudioContract()
    toastAdd.mockReset()
    listReferenceAudio.mockReset()
    uploadReferenceAudio.mockReset()
    deleteReferenceAudio.mockReset()
    listCommunityVoices.mockReset()
    installCommunityVoices.mockReset()
    removeCommunityVoices.mockReset()
    confirmRequire.mockReset()
    scanEngineParams.mockReset()
    listCommunityVoices.mockResolvedValue({
      installed: false,
      items: [
        {
          id: 'demo_1_man',
          label: 'Demo 1 (man)',
          reference_text: 'okay, a short demo line.',
          installed: false,
        },
      ],
    })
    listReferenceAudio.mockResolvedValue([
      {
        path: '/app/data/models/audio-cpp/reference-audio/audio-demo/refs/voice.wav',
        relative_path: 'refs/voice.wav',
        display_path: 'refs/voice.wav',
        filename: 'voice.wav',
        size_bytes: 2048,
        used_by: ['voice_presets.assistant.voice_ref'],
      },
    ])
    uploadReferenceAudio.mockResolvedValue({
      path: '/app/data/models/audio-cpp/reference-audio/audio-demo/refs/new.wav',
      relative_path: 'refs/new.wav',
      display_path: 'refs/new.wav',
      filename: 'new.wav',
      size_bytes: 1024,
    })
    deleteReferenceAudio.mockResolvedValue(undefined)
  })

  it('loads and renders reference audio library on the Assets tab', async () => {
    const wrapper = mountComponent()
    await flushPromises()

    expect(listReferenceAudio).toHaveBeenCalledWith('audio/demo')

    await openAssetsTab(wrapper)
    await flushPromises()

    expect(wrapper.text()).toContain('Reference audio')
    expect(wrapper.text()).toContain('refs/voice.wav')
    expect(wrapper.text()).toContain('2.0 KB')
    expect(wrapper.text()).toContain('voice_presets.assistant.voice_ref')
  })

  it('uploads a WAV through the hidden file input', async () => {
    const wrapper = mountComponent()
    await openAssetsTab(wrapper)

    const file = new File(['wav'], 'new.wav', { type: 'audio/wav' })
    await selectReferenceAudioFile(wrapper, file)

    expect(uploadReferenceAudio).toHaveBeenCalledWith('audio/demo', file)
    expect(listReferenceAudio.mock.calls.length).toBeGreaterThanOrEqual(2)
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', summary: 'Reference audio uploaded' }),
    )
  })

  it('uploads after a delayed list resolves and the assets tab is ready', async () => {
    const gates = holdReferenceAudioLoads()
    const wrapper = mountComponent()
    const tab = wrapper.findAll('button').find((button) => button.text().includes('Assets'))
    await tab.trigger('click')
    await flushPromises()
    expect(wrapper.text()).toContain('Loading reference audio')
    expect(uploadReferenceAudio).not.toHaveBeenCalled()

    listReferenceAudio.mockResolvedValue([libraryItem])
    for (const gate of gates) gate.resolve([libraryItem])
    await vi.waitFor(() => {
      if (!wrapper.get('#audio-config-panel-assets').isVisible()) {
        throw new Error('assets tab is not visible')
      }
      if (wrapper.text().includes('Loading reference audio')) {
        throw new Error('reference audio is still loading')
      }
      expect(wrapper.text()).toContain('refs/voice.wav')
    })

    const file = new File(['wav'], 'new.wav', { type: 'audio/wav' })
    await selectReferenceAudioFile(wrapper, file)
    expect(uploadReferenceAudio).toHaveBeenCalledWith('audio/demo', file)
  })

  it('keeps the newer reference-audio list when an older load resolves last', async () => {
    const gates = holdReferenceAudioLoads()
    const wrapper = mountComponent()
    const tab = wrapper.findAll('button').find((button) => button.text().includes('Assets'))
    await tab.trigger('click')
    await flushPromises()
    expect(gates.length).toBeGreaterThanOrEqual(2)

    const fresh = { ...libraryItem, filename: 'fresh.wav', display_path: 'refs/fresh.wav' }
    const stale = { ...libraryItem, filename: 'stale.wav', display_path: 'refs/stale.wav' }
    gates[gates.length - 1].resolve([fresh])
    await flushPromises()
    gates[0].resolve([stale])
    await flushPromises()

    expect(wrapper.text()).toContain('refs/fresh.wav')
    expect(wrapper.text()).not.toContain('refs/stale.wav')
  })

  it('does not toast when reference audio is still loading at unmount', async () => {
    const gates = holdReferenceAudioLoads()
    const wrapper = mountComponent()
    await flushPromises()
    expect(gates.length).toBeGreaterThan(0)
    wrapper.unmount()
    gates[0].reject(new Error('PLANTED_LOAD_FAILURE'))
    for (const gate of gates.slice(1)) gate.resolve([])
    await flushPromises()
    expect(toastAdd).not.toHaveBeenCalled()
  })

  it('does not toast when an upload is still pending at unmount', async () => {
    const upload = deferred()
    uploadReferenceAudio.mockReturnValue(upload.promise)
    const wrapper = mountComponent()
    await openAssetsTab(wrapper)
    const file = new File(['wav'], 'new.wav', { type: 'audio/wav' })
    const pending = selectReferenceAudioFile(wrapper, file)
    await flushPromises()
    expect(uploadReferenceAudio).toHaveBeenCalledWith('audio/demo', file)
    wrapper.unmount()
    upload.resolve({
      path: '/app/data/models/audio-cpp/reference-audio/audio-demo/refs/new.wav',
      relative_path: 'refs/new.wav',
      display_path: 'refs/new.wav',
    })
    await pending
    await flushPromises()
    expect(toastAdd).not.toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'Reference audio uploaded' }),
    )
  })

  it('still uploads when the change listener was attached under a future clock', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2035-01-01T00:00:00Z'))
    const wrapper = mountComponent()
    vi.useRealTimers()

    const tab = wrapper.findAll('button').find((button) => button.text().includes('Assets'))
    await tab.trigger('click')
    await flushPromises()

    const file = new File(['wav'], 'new.wav', { type: 'audio/wav' })
    const input = wrapper.get('input[type="file"]')
    Object.defineProperty(input.element, 'files', {
      configurable: true,
      value: [file],
    })
    await input.trigger('change')
    await flushPromises()
    expect(uploadReferenceAudio).toHaveBeenCalledTimes(1)
    expect(uploadReferenceAudio).toHaveBeenCalledWith('audio/demo', file)
  })

  it('rejects oversized WAV uploads before calling the API', async () => {
    const wrapper = mountComponent()
    await openAssetsTab(wrapper)

    const file = { name: 'huge.wav', size: 60 * 1024 * 1024 + 1, type: 'audio/wav' }
    await selectReferenceAudioFile(wrapper, file)

    expect(uploadReferenceAudio).not.toHaveBeenCalled()
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'warn', summary: 'Upload too large' }),
    )
  })

  it('keeps preset name and voice_id inputs editable across keystrokes', async () => {
    const config = {
      engine: 'audio_cpp',
      family: 'pocket_tts',
      task: 'tts',
      voice_presets: {
        assistant: { voice_id: '' },
      },
      default_voice_preset: 'assistant',
    }
    const wrapper = mountComponent({
      config,
      paramRegistry: {
        sections: [],
        scan_error: null,
        scan_pending: false,
        task_profile: {
          label: 'PocketTTS',
          workflows: ['preset', 'clone'],
          summary: 'Built-in voices.',
        },
        request_field_groups: [
          {
            id: 'voice',
            label: 'Voice',
            fields: [
              {
                key: 'voice_id',
                label: 'Built-in voice id',
                type: 'string',
                placeholder: 'alba',
                preset_field: true,
              },
            ],
          },
        ],
        request_defaults_key: 'speech_defaults',
        api_endpoint: '/v1/audio/speech',
      },
    })
    await flushPromises()
    await openAssetsTab(wrapper)
    await flushPromises()

    const nameInput = wrapper.find('input[placeholder="preset-name"]')
    const voiceIdInput = wrapper.find('input[placeholder="alba"]')
    expect(nameInput.exists()).toBe(true)
    expect(voiceIdInput.exists()).toBe(true)

    const nameNode = nameInput.element
    const voiceIdNode = voiceIdInput.element

    await nameInput.setValue('assist')
    await nameInput.setValue('assistant-2')
    expect(nameInput.element).toBe(nameNode)
    expect(config.voice_presets.assistant).toBeTruthy()

    await nameInput.trigger('blur')
    await flushPromises()
    expect(config.voice_presets['assistant-2']).toEqual({ voice_id: '' })
    expect(config.voice_presets.assistant).toBeUndefined()

    const voiceIdAfterRename = wrapper.find('input[placeholder="alba"]')
    await voiceIdAfterRename.setValue('a')
    await voiceIdAfterRename.setValue('al')
    await voiceIdAfterRename.setValue('alba')
    expect(voiceIdAfterRename.element).toBe(voiceIdNode)
    expect(config.voice_presets['assistant-2'].voice_id).toBe('alba')
  })

  it('offers packaged voice ids as a picker on voice_id fields', async () => {
    const config = {
      engine: 'audio_cpp',
      family: 'pocket_tts',
      task: 'tts',
      voice_presets: {
        assistant: { voice_id: '' },
      },
      default_voice_preset: 'assistant',
    }
    const wrapper = mountComponent({
      config,
      paramRegistry: {
        sections: [],
        scan_error: null,
        scan_pending: false,
        packaged_voices: ['alba', 'cosette'],
        task_profile: {
          label: 'PocketTTS',
          workflows: ['preset', 'clone'],
          summary: 'Built-in voices or reference WAV cloning.',
        },
        request_field_groups: [
          {
            id: 'voice',
            label: 'Voice',
            fields: [
              {
                key: 'voice_id',
                label: 'Built-in voice id',
                type: 'string',
                placeholder: 'alba',
                preset_field: true,
                options: [
                  { value: 'alba', label: 'alba' },
                  { value: 'cosette', label: 'cosette' },
                ],
              },
            ],
          },
        ],
        request_defaults_key: 'speech_defaults',
        api_endpoint: '/v1/audio/speech',
      },
    })
    await flushPromises()
    await openAssetsTab(wrapper)
    await flushPromises()

    const labels = wrapper.findAll('select option').map((node) => node.text())
    expect(labels).toContain('alba')
    expect(labels).toContain('cosette')
    expect(wrapper.find('input[placeholder="alba"]').exists()).toBe(false)
  })

  it('rescan passes modelId so the model profile is force-scanned', async () => {
    scanEngineParams.mockResolvedValue({
      ok: true,
      param_count: 4,
      profile_fingerprint: 'abc',
    })
    const wrapper = mountComponent({
      modelId: 'audio-cpp--demo',
      paramRegistry: {
        sections: [],
        scan_error: 'previous scan failed',
        scan_pending: false,
      },
    })
    await flushPromises()

    const rescan = wrapper
      .findAll('button')
      .find((button) => (button.attributes('data-label') || button.text()).includes('Refresh'))
    expect(rescan).toBeTruthy()
    await rescan.trigger('click')
    await flushPromises()

    expect(scanEngineParams).toHaveBeenCalledWith('audio_cpp', null, {
      modelId: 'audio-cpp--demo',
    })
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', summary: 'Parameters scanned' }),
    )
  })

  it('deletes a reference clip from the library', async () => {
    const wrapper = mountComponent()
    await flushPromises()
    await openAssetsTab(wrapper)
    await flushPromises()

    const deleteButton = wrapper
      .findAll('button')
      .find((button) => button.attributes('aria-label') === 'Delete reference audio')
    expect(deleteButton).toBeTruthy()
    await deleteButton.trigger('click')
    await flushPromises()

    expect(deleteReferenceAudio).toHaveBeenCalledWith('audio/demo', 'voice.wav')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'success', summary: 'Reference audio deleted' }),
    )
  })

  it('sets voice_ref on the first preset when Use in preset is clicked', async () => {
    const config = makeProps().config
    const wrapper = mountComponent({ config })
    await flushPromises()
    await openAssetsTab(wrapper)
    await flushPromises()

    const useButton = wrapper.find('button[data-label="Use in preset"]')
    await useButton.trigger('click')

    expect(config.voice_presets.assistant.voice_ref).toBe(
      '/app/data/models/audio-cpp/reference-audio/audio-demo/refs/voice.wav',
    )
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ severity: 'info', summary: 'Preset updated' }),
    )
  })

  it('shows common runtime settings first and uses search-to-add for advanced fields', async () => {
    const wrapper = mountComponent({
      paramRegistry: {
        sections: [
          {
            params: [
              { key: 'family', label: 'Family', type: 'string', scope: 'model', required: true },
              { key: 'task', label: 'Task', type: 'string', scope: 'model', required: true },
              { key: 'mode', label: 'Mode', type: 'string', scope: 'model', required: true },
              { key: 'backend', label: 'Backend', type: 'string', scope: 'process' },
              { key: 'threads', label: 'Threads', type: 'int', scope: 'process' },
              { key: 'log_file', label: 'Log file', type: 'string', scope: 'process' },
            ],
          },
        ],
      },
    })
    await flushPromises()
    await openRuntimeTab(wrapper)

    expect(wrapper.text()).toContain('Common settings')
    expect(wrapper.text()).toContain('Family')
    expect(wrapper.text()).toContain('Backend')
    expect(wrapper.text()).toContain('Threads')
    expect(wrapper.text()).not.toContain('Log file')

    await wrapper.get('input#audio-runtime-advanced').setValue(true)
    await flushPromises()

    expect(wrapper.text()).toContain('Search above to add advanced options')
    expect(wrapper.text()).not.toContain('Log file')

    const search = wrapper.get('input[aria-label="Search parameters to add"]')
    await search.setValue('log file')
    await flushPromises()

    expect(wrapper.text()).toContain('Add parameter')
    const tag = wrapper.get('button.param-search-tag')
    expect(tag.text()).toContain('Log file')
    await tag.trigger('click')
    await flushPromises()

    expect(wrapper.text()).toContain('Parameters')
    expect(wrapper.text()).toContain('Log file')
  })

  it('keeps a removed advanced parameter off the pane', async () => {
    const config = {
      session_options: { temperature: 0.8 },
    }
    const wrapper = mountComponent({
      config,
      paramRegistry: {
        sections: [
          {
            params: [
              { key: 'family', label: 'Family', type: 'string', scope: 'model', required: true },
              {
                key: 'temperature',
                label: 'Temperature',
                type: 'float',
                scope: 'session_option',
                default: 0.8,
              },
            ],
          },
        ],
      },
    })
    await flushPromises()
    await openRuntimeTab(wrapper)
    await wrapper.get('input#audio-runtime-advanced').setValue(true)
    await flushPromises()

    expect(wrapper.text()).toContain('Temperature')
    const remove = wrapper
      .findAll('button')
      .find((button) => button.attributes('aria-label') === 'Remove parameter (reset to default)')
    expect(remove).toBeTruthy()
    await remove.trigger('click')
    await flushPromises()

    expect(wrapper.text()).not.toContain('Temperature')
    expect(config.session_options.temperature).toBeNull()
  })

  it('collapses the raw setParams preview until requested', async () => {
    const wrapper = mountComponent({
      config: {
        speech_defaults: { voice: 'assistant' },
      },
    })
    await flushPromises()
    await openDefaultsTab(wrapper)

    const toggle = wrapper.get('button.setparams-preview__toggle')
    expect(toggle.attributes('aria-expanded')).toBe('false')
    expect(wrapper.text()).toContain('Saved request defaults preview')
    expect(wrapper.text()).not.toContain('"voice"')

    await toggle.trigger('click')
    await flushPromises()

    expect(wrapper.get('button.setparams-preview__toggle').attributes('aria-expanded')).toBe('true')
    expect(wrapper.text()).toContain('"voice": "assistant"')
  })

  it('shows instructions policy guidance on Defaults', async () => {
    const wrapper = mountComponent({
      paramRegistry: {
        request_field_groups: [
          {
            id: 'voice',
            label: 'Voice',
            fields: [{ key: 'instructions', label: 'Instructions', type: 'textarea' }],
          },
        ],
        instructions_policy: 'soft_tags',
        supports_voice_presets: true,
      },
    })
    await flushPromises()
    await openDefaultsTab(wrapper)

    expect(wrapper.text()).toContain('/audioapi/v1/tasks/run')
    expect(wrapper.text()).toContain('comma-separated voice attributes')
  })

  it('surfaces required non-common params in Common settings', async () => {
    const wrapper = mountComponent({
      paramRegistry: {
        sections: [
          {
            params: [
              { key: 'family', label: 'Family', type: 'string', scope: 'model', required: true },
              { key: 'task', label: 'Task', type: 'string', scope: 'model', required: true },
              {
                key: 'package_flag',
                label: 'Package flag',
                type: 'string',
                scope: 'load_option',
                required: true,
              },
              { key: 'log_file', label: 'Log file', type: 'string', scope: 'process' },
            ],
          },
        ],
      },
    })
    await flushPromises()
    await openRuntimeTab(wrapper)

    expect(wrapper.text()).toContain('Package flag')
    expect(wrapper.text()).not.toContain('Log file')
  })

  it('leaves optional session options out of Common settings', async () => {
    const wrapper = mountComponent({
      paramRegistry: {
        sections: [
          {
            params: [
              { key: 'family', label: 'Family', type: 'string', scope: 'model', required: true },
              {
                key: 'echo_tts.reference_duration_sec',
                label: 'Reference duration (seconds)',
                type: 'float',
                scope: 'session_option',
              },
              { key: 'log_file', label: 'Log file', type: 'string', scope: 'process' },
            ],
          },
        ],
      },
    })
    await flushPromises()
    await openRuntimeTab(wrapper)

    expect(wrapper.text()).not.toContain('Reference duration (seconds)')
    expect(wrapper.text()).not.toContain('Log file')
  })

  it('keeps request-only docs on the Defaults tab', async () => {
    const wrapper = mountComponent({
      paramRegistry: {
        task_profile: {
          label: 'OmniVoice',
          workflows: ['clone'],
          summary: 'Clone from reference audio.',
        },
        sections: [
          {
            params: [
              {
                key: 'temperature',
                label: 'Temperature',
                type: 'float',
                scope: 'request_option',
                read_only: true,
                supported: true,
              },
            ],
          },
        ],
        request_field_groups: [
          {
            id: 'sampling',
            label: 'Sampling',
            fields: [{ key: 'temperature', label: 'Temperature', type: 'float' }],
          },
        ],
        supports_voice_presets: true,
      },
    })
    await flushPromises()
    await openDefaultsTab(wrapper)

    expect(wrapper.text()).toContain('Task request defaults')
    expect(wrapper.text()).toContain('Temperature')
    expect(wrapper.text()).toContain('Request-only parameters')
    expect(wrapper.text()).toContain('API example')
  })

  it('does not warn to re-review settings after an engine contract change', async () => {
    const wrapper = mountComponent({
      config: {
        last_reviewed_fingerprint: 'old-fingerprint',
      },
      paramRegistry: {
        contract_fingerprint: 'new-fingerprint',
        contract_changed: true,
        contract_review_required: true,
      },
    })
    await flushPromises()

    expect(wrapper.text()).not.toContain('This audio.cpp build changed')
    expect(wrapper.text()).not.toContain('Mark reviewed')
  })

  it('downloads community preset voices from the Assets tab', async () => {
    installCommunityVoices.mockResolvedValue({
      installed: true,
      items: [
        {
          id: 'demo_1_man',
          label: 'Demo 1 (man)',
          reference_text: 'okay, a short demo line.',
          installed: true,
        },
      ],
    })
    const wrapper = mountComponent()
    await flushPromises()
    await openAssetsTab(wrapper)

    expect(wrapper.text()).toContain('Demo 1 (man)')
    expect(wrapper.text()).toContain('Not downloaded')
    const download = wrapper
      .findAll('button')
      .find((button) => button.text().includes('Download preset voices'))
    expect(download).toBeTruthy()
    await download.trigger('click')
    await flushPromises()

    expect(installCommunityVoices).toHaveBeenCalled()
    expect(wrapper.text()).toContain('Installed')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'Community preset voices installed' }),
    )
  })

  it('removes installed community preset voices after confirmation', async () => {
    listCommunityVoices.mockResolvedValue({
      installed: true,
      items: [
        {
          id: 'demo_1_man',
          label: 'Demo 1 (man)',
          reference_text: 'okay, a short demo line.',
          installed: true,
        },
      ],
    })
    removeCommunityVoices.mockResolvedValue({
      installed: false,
      items: [
        {
          id: 'demo_1_man',
          label: 'Demo 1 (man)',
          reference_text: 'okay, a short demo line.',
          installed: false,
        },
      ],
    })
    const wrapper = mountComponent()
    await flushPromises()
    await openAssetsTab(wrapper)

    const removeButton = wrapper
      .findAll('button')
      .find((button) => button.text().includes('Remove preset voices'))
    expect(removeButton).toBeTruthy()
    await removeButton.trigger('click')
    await flushPromises()

    expect(removeCommunityVoices).not.toHaveBeenCalled()
    expect(confirmRequire).toHaveBeenCalledTimes(1)
    const confirmation = confirmRequire.mock.calls[0][0]
    expect(confirmation.acceptClass).toContain('danger')

    await confirmation.accept()
    await flushPromises()

    expect(removeCommunityVoices).toHaveBeenCalled()
    expect(wrapper.text()).toContain('Not downloaded')
    expect(toastAdd).toHaveBeenCalledWith(
      expect.objectContaining({ summary: 'Community preset voices removed' }),
    )
    // Back to a clean slate: the remove button disappears.
    expect(
      wrapper.findAll('button').find((button) => button.text().includes('Remove preset voices')),
    ).toBeFalsy()
  })

  it('hides the remove control while no community voice is installed', async () => {
    const wrapper = mountComponent()
    await flushPromises()
    await openAssetsTab(wrapper)

    expect(
      wrapper.findAll('button').find((button) => button.text().includes('Remove preset voices')),
    ).toBeFalsy()
  })

  it('reports a network contract failure as a connection error, not an old build', async () => {
    audioContractLoaded.value = false
    audioContractStatus.value = 0
    audioContractError.value = 'Failed to fetch'
    audioContractSchemaMismatch.value = false

    const wrapper = mountComponent()
    await flushPromises()

    expect(wrapper.text()).toContain('Could not load the audio.cpp integration contract')
    expect(wrapper.text()).toContain('Failed to fetch')
    expect(wrapper.text()).toContain('not a build-version signal')
    expect(wrapper.text()).not.toContain('build is too old')
  })

  it('reports a 500 contract failure as a server error', async () => {
    audioContractLoaded.value = false
    audioContractStatus.value = 500
    audioContractError.value = 'contract composer crashed'
    audioContractSchemaMismatch.value = false

    const wrapper = mountComponent()
    await flushPromises()

    expect(wrapper.text()).toContain('Could not load the audio.cpp integration contract')
    expect(wrapper.text()).toContain('contract composer crashed')
    expect(wrapper.text()).not.toContain('build is too old')
  })

  it('reports a 409 as no active modern engine', async () => {
    audioContractLoaded.value = false
    audioContractStatus.value = 409
    audioContractError.value = 'No composed audio.cpp contract is available.'
    audioContractSchemaMismatch.value = false

    const wrapper = mountComponent()
    await flushPromises()

    expect(wrapper.text()).toContain('No active modern audio.cpp engine')
    expect(wrapper.text()).toContain('v0.9.1')
    expect(wrapper.text()).not.toContain('build is too old')
  })

  it('reports a contract schema mismatch as a schema problem', async () => {
    const mismatchedSchema = `${AUDIO_CONTRACT_SCHEMA}-v99`
    audioContractLoaded.value = false
    audioContractStatus.value = 200
    audioContractError.value = `Audio contract schema mismatch: expected ${AUDIO_CONTRACT_SCHEMA}, received ${mismatchedSchema}.`
    audioContractSchemaMismatch.value = true

    const wrapper = mountComponent()
    await flushPromises()

    expect(wrapper.text()).toContain('audio.cpp contract schema mismatch')
    expect(wrapper.text()).toContain(mismatchedSchema)
    expect(wrapper.text()).not.toContain('build is too old')
  })
})
