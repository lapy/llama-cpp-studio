import { afterEach, describe, it, expect } from 'vitest'
import { ref } from 'vue'

import {
  AUDIO_NESTED_SCOPE_KEYS,
  AUDIO_STUDIO_KNOWN_KEYS,
  buildSwapSetParamsPreview,
  coerceAudioParamValue,
  defaultValueForAudioParam,
  delimitedEnumSeparator,
  fieldStorageHint,
  instructionsPolicyHint,
  isDelimitedEnumParam,
  jsonParamDisplay,
  normalizeCsvEnumValue,
  normalizeSelectOptions,
  paramDescriptionTooltip,
  paramMatchesSearch,
  pruneStaleAudioRequestDefaults,
  useAudioModelConfig,
} from './useAudioModelConfig.js'
import { audioContract, resetAudioContract } from './useAudioContract.js'
import { audioContractFixture } from '@/test-fixtures/audioContract'
import { DEFAULT_AUDIO_ENGINE_ID } from '@/engines/registry'

describe('useAudioModelConfig pure helpers', () => {
  it('defaultValueForAudioParam handles repeatable, flag, and scalar defaults', () => {
    expect(defaultValueForAudioParam({ value_kind: 'repeatable', default: ['a'] })).toEqual(['a'])
    expect(defaultValueForAudioParam({ value_kind: 'repeatable' })).toEqual([])
    expect(defaultValueForAudioParam({ value_kind: 'flag', negative_flag: '--no-x' })).toBeNull()
    expect(defaultValueForAudioParam({ value_kind: 'flag' })).toBe(true)
    expect(defaultValueForAudioParam({ default: 3 })).toBe(3)
    expect(defaultValueForAudioParam({})).toBeNull()
  })

  it('normalizeCsvEnumValue splits csv and semicolon enums', () => {
    const csv = { value_kind: 'csv_enum' }
    const semi = { value_kind: 'semicolon_enum' }
    expect(normalizeCsvEnumValue('a, b , ,c', csv)).toEqual(['a', 'b', 'c'])
    expect(normalizeCsvEnumValue('a;b', semi)).toEqual(['a', 'b'])
    expect(normalizeCsvEnumValue(['x'], csv)).toEqual(['x'])
    expect(normalizeCsvEnumValue('', csv)).toEqual([])
  })

  it('isDelimitedEnumParam and delimitedEnumSeparator agree', () => {
    const param = { value_kind: 'semicolon_enum' }
    expect(isDelimitedEnumParam(param)).toBe(true)
    expect(delimitedEnumSeparator(param)).toBe(';')
  })

  it('jsonParamDisplay pretty-prints JSON and preserves invalid strings', () => {
    expect(jsonParamDisplay('{"a":1}')).toBe('{\n  "a": 1\n}')
    expect(jsonParamDisplay('not-json')).toBe('not-json')
    expect(jsonParamDisplay({ b: 2 })).toBe('{\n  "b": 2\n}')
    expect(jsonParamDisplay(null)).toBe('')
  })

  it('paramMatchesSearch requires all tokens and can hide unsupported', () => {
    const param = {
      key: 'temperature',
      label: 'Temperature',
      description: 'Sampling temperature',
      supported: false,
    }
    expect(paramMatchesSearch(param, 'temperature sampling')).toBe(true)
    expect(paramMatchesSearch(param, 'temperature missing')).toBe(false)
    expect(paramMatchesSearch(param, 'temperature', true)).toBe(false)
  })

  it('paramDescriptionTooltip includes flags', () => {
    const tooltip = paramDescriptionTooltip({
      label: 'Lazy load',
      description: 'Defer weights',
      primary_flag: '--lazy-load',
      negative_flag: '--no-lazy-load',
    })
    expect(tooltip).toContain('Defer weights')
    expect(tooltip).toContain('--lazy-load')
    expect(tooltip).toContain('--no-lazy-load')
  })

  it('fieldStorageHint distinguishes preset, nested, path, and proxy storage', () => {
    expect(
      fieldStorageHint({ key: 'voice_id', preset_field: true }, { presetField: true }),
    ).toContain('voice presets')
    expect(fieldStorageHint({ key: 'speaker', nested: true, options_key: 'speaker' })).toContain(
      'options.speaker',
    )
    expect(fieldStorageHint({ key: 'voice_ref', type: 'path' })).toContain('package folder')
    expect(fieldStorageHint({ key: 'voice' }, { viaProxy: false })).toBe('')
  })

  it('exports studio known keys used by ModelConfig preservation', () => {
    expect(AUDIO_STUDIO_KNOWN_KEYS).toContain('task_defaults')
    expect(AUDIO_STUDIO_KNOWN_KEYS).toContain('speech_defaults')
    expect(AUDIO_STUDIO_KNOWN_KEYS).toContain('transcription_defaults')
    expect(AUDIO_NESTED_SCOPE_KEYS.load_option).toBe('load_options')
  })
})

function makeComposable(overrides = {}) {
  const config = ref({
    family: 'omnivoice',
    task: 'tts',
    mode: 'offline',
    backend: 'cuda',
    speech_defaults: {},
    voice_presets: {},
    load_options: {},
    session_options: {},
    ...overrides.config,
  })
  const paramRegistry = ref({
    sections: [],
    task_profile: {
      label: 'OmniVoice',
      workflows: ['clone', 'design'],
      summary: 'Clone or design voices.',
      api_hint: 'Use presets.',
    },
    request_field_groups: [
      {
        id: 'voice',
        label: 'Voice',
        fields: [
          { key: 'voice_ref', label: 'Reference', type: 'path', preset_field: true },
          { key: 'instructions', label: 'Instructions', type: 'textarea' },
        ],
      },
    ],
    request_defaults_key: overrides.request_defaults_key || 'speech_defaults',
    api_endpoint: overrides.api_endpoint || '/v1/audio/speech',
    api_example_hint: 'OpenAI-compatible speech synthesis request.',
    inspection: {
      family: 'omnivoice',
      tasks: [{ task: 'tts', modes: ['offline', 'streaming'] }],
    },
    ...overrides.registry,
  })
  const enginesStore = {
    engineDescriptors: [
      { id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu', 'cuda'] },
    ],
  }
  const stableModelId = ref('audio-demo')
  return useAudioModelConfig(config, paramRegistry, enginesStore, stableModelId)
}

describe('useAudioModelConfig composable', () => {
  it('shows disabled UI as off even when saved config enables it', () => {
    const state = makeComposable({ config: { ui: true } })
    const param = { key: 'ui', scope: 'process', supported: false, forced_value: false }
    expect(state.audioParamValue(param)).toBe(false)
    state.setAudioParamValue(param, true)
    expect(state.audioParamValue(param)).toBe(false)
  })

  it('reports the single generic task kind regardless of the configured task', () => {
    const tts = makeComposable()
    expect(tts.audioTaskKind.value).toBe('task')
    expect(tts.requestDefaultsSectionTitle.value).toBe('Task request defaults')
    expect(tts.taskKindMeta.value.short).toBe('Task')

    const asr = makeComposable({
      request_defaults_key: 'transcription_defaults',
      api_endpoint: '/v1/audio/transcriptions',
      registry: {
        task_profile: { label: 'Nemotron ASR', workflows: ['offline'], summary: 'ASR' },
      },
      config: { task: 'asr', family: 'nemotron_asr', transcription_defaults: {} },
    })
    expect(asr.audioTaskKind.value).toBe('task')
    expect(asr.requestDefaultsSectionTitle.value).toBe('Task request defaults')
  })

  it('supportsVoicePresets follows registry flag (speech_defaults), including vc', () => {
    const tts = makeComposable({
      registry: { supports_voice_presets: true },
    })
    expect(tts.supportsVoicePresets.value).toBe(true)

    const vc = makeComposable({
      request_defaults_key: 'speech_defaults',
      api_endpoint: '/v1/audio/speech',
      config: { family: 'chatterbox', task: 'vc', speech_defaults: {} },
      registry: { supports_voice_presets: true },
    })
    expect(vc.supportsVoicePresets.value).toBe(true)

    const gen = makeComposable({
      request_defaults_key: 'task_defaults',
      api_endpoint: '/audioapi/v1/tasks/run',
      config: { family: 'ace_step', task: 'gen', task_defaults: {} },
      registry: { supports_voice_presets: false },
    })
    expect(gen.supportsVoicePresets.value).toBe(false)

    const asr = makeComposable({
      request_defaults_key: 'transcription_defaults',
      api_endpoint: '/v1/audio/transcriptions',
      config: { task: 'asr', family: 'nemotron_asr', transcription_defaults: {} },
      registry: { supports_voice_presets: false },
    })
    expect(asr.supportsVoicePresets.value).toBe(false)
  })

  it('pruneStaleAudioRequestDefaults clears non-active defaults objects', () => {
    const config = {
      speech_defaults: { temperature: 0.7 },
      task_defaults: { text: 'x' },
      voice_presets: { a: { voice_id: '1' } },
      default_voice_preset: 'a',
    }
    expect(pruneStaleAudioRequestDefaults(config, 'task_defaults')).toBe(true)
    expect(config.speech_defaults).toEqual({})
    expect(config.task_defaults).toEqual({ text: 'x' })
    expect(config.voice_presets).toEqual({})
    expect(config.default_voice_preset).toBeNull()
  })

  it('pruneStaleAudioRequestDefaults keeps voice presets when staying on speech_defaults', () => {
    const config = {
      speech_defaults: { temperature: 0.7 },
      task_defaults: { text: 'x' },
      voice_presets: { a: { voice_id: '1' } },
      default_voice_preset: 'a',
    }
    expect(pruneStaleAudioRequestDefaults(config, 'speech_defaults')).toBe(true)
    expect(config.speech_defaults).toEqual({ temperature: 0.7 })
    expect(config.task_defaults).toEqual({})
    expect(config.voice_presets).toEqual({ a: { voice_id: '1' } })
    expect(config.default_voice_preset).toBe('a')
  })

  it('instructionsPolicyHint describes soft_tags caption and text_prefix policies', () => {
    expect(instructionsPolicyHint('soft_tags')).toContain('comma-separated')
    expect(instructionsPolicyHint('soft_tags')).toContain('Studio fallback')
    expect(
      instructionsPolicyHint('soft_tags', {
        source: 'engine',
        vocabulary: ['female', 'calm'],
      }),
    ).toContain('from engine')
    expect(
      instructionsPolicyHint('soft_tags', {
        source: 'engine',
        vocabulary: ['female', 'calm'],
      }),
    ).toContain('female')
    expect(instructionsPolicyHint('caption_option')).toContain('options.caption')
    expect(instructionsPolicyHint('text_prefix')).toContain('start of input text')
    expect(instructionsPolicyHint('openai_instruct')).toContain('Natural-language')
    expect(instructionsPolicyHint('none')).toContain('does not accept')
    expect(instructionsPolicyHint('')).toBe('')
  })

  it('buildSwapSetParamsPreview coerces numeric speech fields like the backend', () => {
    expect(
      buildSwapSetParamsPreview('speech_defaults', {
        temperature: '0.70',
        top_k: '8',
        seed: '12',
        instructions: '  warm  ',
        options: { speaker: ' Vivian ' },
      }),
    ).toEqual({
      temperature: 0.7,
      top_k: 8,
      seed: 12,
      instructions: 'warm',
      options: { speaker: 'Vivian' },
    })
  })

  it('swapSetParamsPreview mirrors backend speech and transcription mapping', () => {
    const tts = makeComposable({
      config: {
        speech_defaults: {
          instructions: 'warm narrator',
          temperature: 0.7,
          options: { speaker: 'Vivian' },
        },
      },
    })
    expect(tts.swapSetParamsPreview.value).toEqual({
      instructions: 'warm narrator',
      temperature: 0.7,
      options: { speaker: 'Vivian' },
    })
    expect(tts.configuredDefaultsCount.value).toBe(3)

    const asr = makeComposable({
      request_defaults_key: 'transcription_defaults',
      api_endpoint: '/v1/audio/transcriptions',
      config: {
        task: 'asr',
        family: 'qwen3_asr',
        transcription_defaults: {
          language: 'en',
          prompt: 'Transcribe clearly.',
          options: { num_beams: 4 },
        },
      },
    })
    expect(asr.swapSetParamsPreview.value).toEqual({
      language: 'en',
      options: { num_beams: 4, text: 'Transcribe clearly.' },
    })
  })

  it('coerceAudioParamValue normalizes numeric strings for int and float params', () => {
    expect(coerceAudioParamValue({ type: 'int' }, '0')).toBe(0)
    expect(coerceAudioParamValue({ scalar_type: 'int' }, '4')).toBe(4)
    expect(coerceAudioParamValue({ type: 'float' }, '0.5')).toBe(0.5)
    expect(coerceAudioParamValue({ type: 'string' }, '0')).toBe('0')
  })

  it('injects curated sidecar session fields for aligned ASR', () => {
    const config = ref({
      task: 'asr',
      mode: 'offline',
      family: 'qwen3_asr',
      backend: 'cuda',
      load_options: {},
      session_options: {},
      transcription_defaults: {},
    })
    const paramRegistry = ref({
      sections: [{ params: [] }],
      task_profile: { label: 'Qwen3 ASR', workflows: ['offline'], summary: 'ASR' },
      request_field_groups: [],
      request_defaults_key: 'transcription_defaults',
      api_endpoint: '/v1/audio/transcriptions',
      sidecar_session_fields: [
        {
          key: 'qwen3_asr.forced_aligner_model_path',
          label: 'Forced aligner model path',
          type: 'path',
          scope: 'session_option',
          dependency: {
            kind: 'model',
            family: 'qwen3_forced_aligner',
            required: false,
          },
        },
        {
          key: 'vevo2.whisper_model_path',
          label: 'Whisper model path',
          type: 'path',
          scope: 'load_option',
          dependency: {
            kind: 'external',
            family: 'whisper',
            required: false,
          },
        },
      ],
    })
    const api = useAudioModelConfig(
      config,
      paramRegistry,
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-qwen3'),
    )
    const keys = api.audioEditableParams.value.map((param) => param.key)
    expect(keys).toContain('qwen3_asr.forced_aligner_model_path')
    expect(keys).toContain('vevo2.whisper_model_path')
    expect(
      api.audioEditableParams.value.find((param) => param.key === 'vevo2.whisper_model_path')
        ?.scope,
    ).toBe('load_option')
    api.setAudioParamValue(
      { key: 'qwen3_asr.forced_aligner_model_path', scope: 'session_option' },
      '/models/Qwen3-ForcedAligner-0.6B',
    )
    expect(config.value.session_options['qwen3_asr.forced_aligner_model_path']).toBe(
      '/models/Qwen3-ForcedAligner-0.6B',
    )
  })

  it('setAudioParamValue coerces numeric strings for int params', () => {
    const config = ref({
      task: 'tts',
      mode: 'streaming',
      family: 'omnivoice',
      backend: 'cuda',
      load_options: {},
      session_options: {},
      speech_defaults: {},
      voice_presets: {},
    })
    const paramRegistry = ref({
      sections: [
        {
          params: [
            { key: 'language', scope: 'load_option', type: 'string' },
            { key: 'temperature', scope: 'session_option', type: 'float' },
            { key: 'task', scope: 'model', type: 'string' },
            { key: 'mode', scope: 'model', type: 'string' },
          ],
        },
      ],
      task_profile: { label: 'OmniVoice', workflows: [], summary: 'x' },
      request_field_groups: [],
      request_defaults_key: 'speech_defaults',
      api_endpoint: '/v1/audio/speech',
      inspection: {
        tasks: [
          { task: 'tts', modes: ['offline', 'streaming'] },
          { task: 'asr', modes: ['offline'] },
        ],
      },
    })
    const api = useAudioModelConfig(
      config,
      paramRegistry,
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-demo'),
    )

    api.setAudioParamValue({ key: 'language', scope: 'load_option' }, 'en')
    api.setAudioParamValue({ key: 'temperature', scope: 'session_option' }, 0.5)
    api.setAudioParamValue({ key: 'device', scope: 'process', type: 'int' }, '0')
    expect(config.value.load_options.language).toBe('en')
    expect(config.value.session_options.temperature).toBe(0.5)
    expect(config.value.device).toBe(0)

    api.setAudioParamValue({ key: 'task', scope: 'model' }, 'asr')
    expect(config.value.task).toBe('asr')
    expect(config.value.mode).toBe('offline')
  })

  it('setAudioParamValue stores null for cleared optional params', () => {
    const config = ref({
      task: 'tts',
      mode: 'offline',
      family: 'omnivoice',
      backend: 'cuda',
      load_options: { language: 'en' },
      session_options: { temperature: 0.5 },
      speech_defaults: { instructions: 'female' },
    })
    const paramRegistry = ref({
      sections: [
        {
          params: [
            { key: 'language', scope: 'load_option', type: 'string' },
            { key: 'temperature', scope: 'session_option', type: 'float' },
          ],
        },
      ],
      task_profile: { label: 'OmniVoice', workflows: [], summary: 'x' },
      request_field_groups: [
        {
          id: 'voice',
          label: 'Voice',
          fields: [{ key: 'instructions', label: 'Instructions', type: 'textarea' }],
        },
      ],
      request_defaults_key: 'speech_defaults',
      api_endpoint: '/v1/audio/speech',
      inspection: { tasks: [{ task: 'tts', modes: ['offline'] }] },
    })
    const api = useAudioModelConfig(
      config,
      paramRegistry,
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-demo'),
    )

    api.setAudioParamValue({ key: 'language', scope: 'load_option' }, '')
    api.setAudioParamValue({ key: 'temperature', scope: 'session_option' }, null)
    api.setRequestDefaultValue({ key: 'instructions', label: 'Instructions', type: 'textarea' }, '')

    expect(config.value.load_options.language).toBeNull()
    expect(config.value.session_options.temperature).toBeNull()
    expect(config.value.speech_defaults.instructions).toBeNull()
    expect(api.audioParamValue({ key: 'language', scope: 'load_option' })).toBeNull()
    expect(api.swapSetParamsPreview.value).toBeNull()
  })

  it('voice preset CRUD dedupes names and updates default preset', () => {
    const config = ref({
      family: 'omnivoice',
      task: 'tts',
      mode: 'offline',
      backend: 'cuda',
      speech_defaults: {},
      voice_presets: { 'preset-1': {} },
      default_voice_preset: 'preset-1',
    })
    const paramRegistry = ref({
      task_profile: { label: 'OmniVoice', workflows: [], summary: 'x' },
      request_field_groups: [],
      request_defaults_key: 'speech_defaults',
      api_endpoint: '/v1/audio/speech',
      inspection: { tasks: [{ task: 'tts', modes: ['offline'] }] },
    })
    const api = useAudioModelConfig(
      config,
      paramRegistry,
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-demo'),
    )

    api.addVoicePreset()
    expect(Object.keys(config.value.voice_presets)).toEqual(['preset-1', 'preset-2'])

    const rowsBeforeRename = api.voicePresetRows.value
    expect(rowsBeforeRename).toHaveLength(2)
    const preset2Id = rowsBeforeRename.find((row) => row.name === 'preset-2')?.id
    expect(preset2Id).toBeTruthy()

    api.setVoicePresetNameDraft('preset-2', 'assistant')
    expect(config.value.voice_presets['preset-2']).toEqual({})
    expect(api.voicePresetNameDraft('preset-2')).toBe('assistant')

    api.commitVoicePresetRename('preset-2')
    expect(config.value.voice_presets.assistant).toEqual({})
    expect(config.value.voice_presets['preset-2']).toBeUndefined()
    expect(config.value.default_voice_preset).toBe('preset-1')
    expect(api.voicePresetRows.value.find((row) => row.name === 'assistant')?.id).toBe(preset2Id)

    api.setVoicePresetField('assistant', 'voice_id', 'M1')
    expect(config.value.voice_presets.assistant.voice_id).toBe('M1')

    api.setVoicePresetField('assistant', 'voice_id', '  M1')
    expect(config.value.voice_presets.assistant.voice_id).toBe('  M1')

    api.removeVoicePreset('assistant')
    expect(config.value.voice_presets.assistant).toBeUndefined()
  })

  it('renameVoicePreset keeps a stable row id across renames', () => {
    const config = ref({
      family: 'omnivoice',
      task: 'tts',
      mode: 'offline',
      backend: 'cuda',
      speech_defaults: {},
      voice_presets: { 'preset-1': {} },
      default_voice_preset: 'preset-1',
    })
    const api = useAudioModelConfig(
      config,
      ref({
        task_profile: { label: 'OmniVoice', workflows: [], summary: 'x' },
        request_field_groups: [],
        request_defaults_key: 'speech_defaults',
        api_endpoint: '/v1/audio/speech',
        inspection: { tasks: [{ task: 'tts', modes: ['offline'] }] },
      }),
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-demo'),
    )

    const originalId = api.voicePresetRows.value[0].id
    api.renameVoicePreset('preset-1', 'assistant')
    expect(api.voicePresetRows.value[0]).toMatchObject({ id: originalId, name: 'assistant' })
  })

  it('keeps invalid preset-name drafts pending and reports why they were not renamed', () => {
    const config = ref({
      family: 'omnivoice',
      task: 'tts',
      mode: 'offline',
      backend: 'cuda',
      speech_defaults: {},
      voice_presets: { 'preset-1': {}, 'preset-2': {} },
      default_voice_preset: 'preset-1',
    })
    const api = useAudioModelConfig(
      config,
      ref({
        task_profile: { label: 'OmniVoice', workflows: [], summary: 'x' },
        request_field_groups: [],
        request_defaults_key: 'speech_defaults',
        api_endpoint: '/v1/audio/speech',
        inspection: { tasks: [{ task: 'tts', modes: ['offline'] }] },
      }),
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-demo'),
    )

    api.setVoicePresetNameDraft('preset-2', 'preset-1')
    expect(api.hasPendingVoicePresetRename.value).toBe(true)
    api.commitVoicePresetRename('preset-2')
    expect(api.voicePresetRenameError('preset-2')).toContain('already exists')
    expect(api.voicePresetNameDraft('preset-2')).toBe('preset-1')
    expect(config.value.voice_presets['preset-2']).toEqual({})

    api.setVoicePresetNameDraft('preset-2', 'assistant')
    api.commitVoicePresetRename('preset-2')
    expect(api.voicePresetRenameError('preset-2')).toBe('')
    expect(api.hasPendingVoicePresetRename.value).toBe(false)
    expect(config.value.voice_presets.assistant).toEqual({})
  })

  it('setRequestDefaultValue syncs prompt and nested option coercion', () => {
    const config = ref({
      family: 'omnivoice',
      task: 'tts',
      mode: 'offline',
      backend: 'cuda',
      speech_defaults: {},
      voice_presets: {},
    })
    const api = useAudioModelConfig(
      config,
      ref({
        task_profile: { label: 'OmniVoice', workflows: [], summary: 'x' },
        request_field_groups: [],
        request_defaults_key: 'speech_defaults',
        api_endpoint: '/v1/audio/speech',
        inspection: { tasks: [{ task: 'tts', modes: ['offline'] }] },
      }),
      { engineDescriptors: [{ id: DEFAULT_AUDIO_ENGINE_ID, available_runtime_backends: ['cpu'] }] },
      ref('audio-demo'),
    )

    const promptField = { key: 'prompt', nested: true, options_key: 'text', type: 'textarea' }
    api.setRequestDefaultValue(promptField, '  meeting context  ')
    expect(config.value.speech_defaults.prompt).toBe('meeting context')

    const beamField = { key: 'num_beams', nested: true, options_key: 'num_beams', type: 'int' }
    api.setRequestDefaultValue(beamField, '4')
    expect(config.value.speech_defaults.options.num_beams).toBe(4)

    api.setRequestDefaultValue({ key: 'stream', type: 'bool' }, true)
    expect(config.value.speech_defaults.stream).toBe(true)
  })

  it('requestApiExample renders the generic tasks-run envelope only', () => {
    const tts = makeComposable({
      config: {
        default_voice_preset: 'assistant',
        speech_defaults: { instructions: 'warm' },
      },
    })
    const example = tts.requestApiExample.value
    expect(example).toContain('/audioapi/v1/tasks/run')
    expect(example).toContain('"request"')
    expect(example).toContain('"instructions": "warm"')
    expect(example).not.toContain('/v1/audio/speech')
    expect(example).not.toContain('Multipart')

    const asr = makeComposable({
      request_defaults_key: 'transcription_defaults',
      api_endpoint: '/v1/audio/transcriptions',
      config: {
        task: 'asr',
        family: 'nemotron_asr',
        transcription_defaults: { language: 'en' },
      },
    })
    expect(asr.requestApiExample.value).toContain('/audioapi/v1/tasks/run')
    expect(asr.requestApiExample.value).toContain('"language": "en"')
    expect(asr.requestApiExample.value).not.toContain('Multipart')
    expect(asr.requestApiExample.value).not.toContain('/v1/audio/transcriptions')
  })

  it('setupChecklist tracks progress for required and optional items', () => {
    const api = makeComposable({
      config: {
        family: 'omnivoice',
        task: 'tts',
        backend: 'cuda',
        voice_presets: { assistant: { voice_id: 'M1' } },
        speech_defaults: { instructions: 'warm' },
      },
      registry: { supports_voice_presets: true },
    })
    expect(api.setupProgress.value).toBeGreaterThan(0)
    const ids = api.setupChecklist.value.map((item) => item.id)
    expect(ids).toContain('family')
    expect(ids).toContain('voice')
    expect(ids).toContain('defaults')
  })

  it('setupChecklist requires a session voice for PocketTTS', () => {
    const api = makeComposable({
      config: {
        family: 'pocket_tts',
        task: 'tts',
        backend: 'cuda',
        voice_presets: {},
      },
      registry: {
        supports_voice_presets: true,
        task_profile: {
          label: 'PocketTTS',
          workflows: ['preset', 'clone'],
          summary: 'Built-in voices or reference WAV cloning.',
          api_hint: 'PocketTTS session prepare() requires a session voice.',
          requires_session_voice: true,
        },
      },
    })
    const voice = api.setupChecklist.value.find((item) => item.id === 'voice')
    expect(voice.label).toBe('Session voice required')
    expect(voice.done).toBe(false)

    api.setVoicePresetField('alba', 'voice_id', 'alba')
    api.setDefaultVoicePresetSelection('alba')
    const updated = api.setupChecklist.value.find((item) => item.id === 'voice')
    expect(updated.done).toBe(true)
  })

  it('seeds a PocketTTS session voice from packaged ids', () => {
    const api = makeComposable({
      config: {
        family: 'pocket_tts',
        task: 'tts',
        backend: 'cuda',
        voice_presets: {},
      },
      registry: {
        packaged_voices: ['alba', 'cosette'],
        task_profile: {
          label: 'PocketTTS',
          workflows: ['preset', 'clone'],
          summary: 'Built-in voices or reference WAV cloning.',
          requires_session_voice: true,
        },
      },
    })
    expect(api.seedSessionVoiceFromPackagedIds()).toBe(true)
    expect(api.defaultVoicePresetSelection.value).toBe('alba')
    expect(api.hasSessionVoice.value).toBe(true)
    expect(api.voicePresetRows.value.map((row) => row.name)).toContain('alba')
  })

  it('audioParamOptions derives mode and backend choices from inspection and descriptors', () => {
    const api = makeComposable()
    const modes = api.audioParamOptions({ key: 'mode' })
    expect(modes.map((item) => item.value)).toEqual(['offline', 'streaming'])
    const backends = api.audioParamOptions({ key: 'backend' })
    expect(backends.map((item) => item.value)).toEqual(['cpu', 'cuda'])
  })

  it('fieldSelectOptions uses packaged voice ids from the field or registry', () => {
    expect(normalizeSelectOptions(['alba', { value: 'cosette' }])).toEqual([
      { value: 'alba', label: 'alba' },
      { value: 'cosette', label: 'cosette' },
    ])
    const fromField = makeComposable().fieldSelectOptions({
      key: 'voice_id',
      options: [{ value: 'alba', label: 'alba' }],
    })
    expect(fromField.map((item) => item.value)).toEqual(['alba'])

    const fromRegistry = makeComposable({
      registry: { packaged_voices: ['cosette', 'alba'] },
    }).fieldSelectOptions({ key: 'voice_id' })
    expect(fromRegistry.map((item) => item.value)).toEqual(['cosette', 'alba'])

    const speakerFromRegistry = makeComposable({
      registry: { packaged_voices: ['Ryan', 'Vivian'] },
    }).fieldSelectOptions({ key: 'speaker' })
    expect(speakerFromRegistry.map((item) => item.value)).toEqual(['Ryan', 'Vivian'])
  })
})

describe('useAudioModelConfig generic execution', () => {
  afterEach(() => resetAudioContract())

  const STALE_SPEECH_POLICY = {
    request_defaults_key: 'speech_defaults',
    api_endpoint: '/v1/audio/speech',
    request_policy: {
      operation_id: 'speech',
      api_endpoint: '/v1/audio/speech',
      body_shape: 'openai-json',
    },
  }

  it('overrides a stale specialized request policy with the generic task route', () => {
    audioContract.value = audioContractFixture()
    const state = makeComposable({ registry: { ...STALE_SPEECH_POLICY } })

    expect(state.requestOperationId.value).toBe('tasks_run')
    expect(state.apiEndpoint.value).toBe('/audioapi/v1/tasks/run')
    expect(state.requestBodyShape.value).toBe('tasks-run')
    expect(state.audioTaskKind.value).toBe('task')
    expect(state.requestApiExample.value).toContain('http://localhost:2000/audioapi/v1/tasks/run')
    expect(state.requestApiExample.value).toContain('"request"')
  })

  it('applies the same generic policy on the offline floor', () => {
    const state = makeComposable({ registry: { ...STALE_SPEECH_POLICY } })

    expect(state.requestOperationId.value).toBe('tasks_run')
    expect(state.apiEndpoint.value).toBe('/audioapi/v1/tasks/run')
    expect(state.requestBodyShape.value).toBe('tasks-run')
    expect(state.audioTaskKind.value).toBe('task')
  })
})
