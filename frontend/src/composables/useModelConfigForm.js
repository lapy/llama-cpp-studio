import { ENGINE_DESCRIPTORS, defaultEngineForModelFormat } from '@/engines/registry'
import {
  modelNamesFromConfig,
  pickModelNames,
  stripEngineNames,
  withoutModelNames,
} from '@/utils/modelConfigNames'
import { buildMediaTaskPayload, mediaTaskConfigFromApi } from '@/utils/modelMediaTaskConfig'

/**
 * Working-form transforms for ModelConfig: the API → form merge, the
 * engine-section stash, and the save/preview payload. Extracted from the view
 * so its line budget stays put when model-level keys (names, media tasks) are
 * added. State refs and the few audio/runtime helpers stay owned by the view
 * and are supplied here as a closure.
 */
export function runtimeKeyFor(engineId) {
  return ENGINE_DESCRIPTORS[engineId]?.runtimeKey || ''
}

export function normalizeSglangRuntime(runtime) {
  return runtime === 'diffusion' ? 'diffusion' : 'llm'
}

export function useModelConfigForm({
  config,
  catalogParamList,
  catalogParamByKey,
  activeParamKeys,
  applyAudioParamsToSection,
  syncRuntimeEnvFromRows,
}) {
  function buildWorkingConfigFromApi(cfg) {
    const engines = stripEngineNames(cfg.engines)
    const engine = cfg.engine ?? defaultEngineForModelFormat('gguf')
    const sec = engines[engine] || {}
    return {
      engine,
      engines,
      ...sec,
      ...modelNamesFromConfig(cfg, engine),
      ...mediaTaskConfigFromApi(cfg),
      ...(runtimeKeyFor(engine)
        ? { [runtimeKeyFor(engine)]: normalizeSglangRuntime(sec[runtimeKeyFor(engine)]) }
        : {}),
    }
  }

  function buildEngineStashFromForm(sourceConfig = config.value) {
    const preserveUnknownAudioKeys = Boolean(
      ENGINE_DESCRIPTORS[sourceConfig.engine]?.configCapabilities?.preserveUnknownKeys,
    )
    const preserveSglangKeys = Boolean(runtimeKeyFor(sourceConfig.engine))
    const previous = sourceConfig.engines?.[sourceConfig.engine]
    const stash =
      (preserveUnknownAudioKeys || preserveSglangKeys) && previous && typeof previous === 'object'
        ? withoutModelNames(previous)
        : {}
    if (preserveSglangKeys) {
      // Only replace the displayed runtime's editable parameters. Keep settings
      // belonging to the other runtime and keys missing from an older CLI scan.
      for (const param of catalogParamList.value) delete stash[param.key]
      stash[runtimeKeyFor(sourceConfig.engine)] = normalizeSglangRuntime(
        sourceConfig[runtimeKeyFor(sourceConfig.engine)],
      )
    }
    delete stash.custom_args
    delete stash.request_options
    if (typeof sourceConfig.custom_args === 'string' && sourceConfig.custom_args.trim()) {
      stash.custom_args = sourceConfig.custom_args
    }
    const se = sourceConfig.runtime_env
    if (se && typeof se === 'object' && !Array.isArray(se)) {
      const cleaned = {}
      for (const [k, v] of Object.entries(se)) {
        const name = String(k).trim()
        if (!name) continue
        if (v == null) continue
        if (typeof v === 'number' && Number.isNaN(v)) continue
        cleaned[name] = typeof v === 'string' ? v : String(v)
      }
      stash.runtime_env = cleaned
    } else {
      stash.runtime_env = {}
    }
    if (Array.isArray(sourceConfig.runtime_env_unset) && sourceConfig.runtime_env_unset.length) {
      stash.runtime_env_unset = sourceConfig.runtime_env_unset
        .map((name) => String(name))
        .filter(Boolean)
    }
    if (sourceConfig.gpu_mode) stash.gpu_mode = sourceConfig.gpu_mode
    if (Array.isArray(sourceConfig.gpu_devices)) {
      stash.gpu_devices = sourceConfig.gpu_devices.map((item) => String(item))
    }
    if (preserveUnknownAudioKeys) {
      applyAudioParamsToSection(stash, sourceConfig)
      for (const nestedKey of ['load_options', 'session_options']) {
        if (
          stash[nestedKey] &&
          typeof stash[nestedKey] === 'object' &&
          !Object.keys(stash[nestedKey]).length
        ) {
          delete stash[nestedKey]
        }
      }
      const presets = sourceConfig.voice_presets
      if (
        presets &&
        typeof presets === 'object' &&
        !Array.isArray(presets) &&
        Object.keys(presets).length
      ) {
        stash.voice_presets = JSON.parse(JSON.stringify(presets))
      } else {
        delete stash.voice_presets
      }
      const defaultPreset = sourceConfig.default_voice_preset
      if (defaultPreset != null && defaultPreset !== '') {
        stash.default_voice_preset = JSON.parse(JSON.stringify(defaultPreset))
      } else {
        delete stash.default_voice_preset
      }
      const speechDefaults = sourceConfig.speech_defaults
      if (
        speechDefaults &&
        typeof speechDefaults === 'object' &&
        !Array.isArray(speechDefaults) &&
        Object.keys(speechDefaults).length
      ) {
        stash.speech_defaults = JSON.parse(JSON.stringify(speechDefaults))
      } else {
        delete stash.speech_defaults
      }
      const transcriptionDefaults = sourceConfig.transcription_defaults
      if (
        transcriptionDefaults &&
        typeof transcriptionDefaults === 'object' &&
        !Array.isArray(transcriptionDefaults) &&
        Object.keys(transcriptionDefaults).length
      ) {
        stash.transcription_defaults = JSON.parse(JSON.stringify(transcriptionDefaults))
      } else {
        delete stash.transcription_defaults
      }
      const taskDefaults = sourceConfig.task_defaults
      if (
        taskDefaults &&
        typeof taskDefaults === 'object' &&
        !Array.isArray(taskDefaults) &&
        Object.keys(taskDefaults).length
      ) {
        stash.task_defaults = JSON.parse(JSON.stringify(taskDefaults))
      } else {
        delete stash.task_defaults
      }
      const reviewedFp = String(sourceConfig.last_reviewed_fingerprint || '').trim()
      if (reviewedFp) {
        stash.last_reviewed_fingerprint = reviewedFp
      } else {
        delete stash.last_reviewed_fingerprint
      }
      return withoutModelNames(stash)
    }
    for (const key of activeParamKeys.value) {
      if (!Object.prototype.hasOwnProperty.call(sourceConfig, key)) continue
      const value = sourceConfig[key]
      const param = catalogParamByKey.value.get(key)
      if (value == null) {
        if (param && param.required !== true) stash[key] = null
        continue
      }
      if (value === '' || (typeof value === 'number' && Number.isNaN(value))) continue
      if (Array.isArray(value)) {
        if (!value.length) continue
        stash[key] = [...value]
        continue
      }
      stash[key] = value
    }
    return withoutModelNames(stash)
  }

  function buildPersistedPayload(sourceConfig = config.value) {
    syncRuntimeEnvFromRows()

    const engines =
      sourceConfig.engines && typeof sourceConfig.engines === 'object'
        ? JSON.parse(JSON.stringify(sourceConfig.engines))
        : {}
    engines[sourceConfig.engine] = buildEngineStashFromForm(sourceConfig)
    const modelNames = pickModelNames(sourceConfig)
    if (typeof modelNames.model_alias === 'string')
      modelNames.model_alias = modelNames.model_alias.trim()
    return {
      engine: sourceConfig.engine,
      ...modelNames,
      ...buildMediaTaskPayload(sourceConfig),
      engines,
    }
  }

  return { buildWorkingConfigFromApi, buildEngineStashFromForm, buildPersistedPayload }
}
