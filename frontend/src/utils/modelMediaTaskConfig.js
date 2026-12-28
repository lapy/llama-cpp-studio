/**
 * Model-level media task handler configuration.
 *
 * These keys sit at the top level of a model config, beside `engine`/`engines`
 * and the model-name keys. Handlers, kinds, presets and GPU profiles are
 * declared by engine descriptors; this module only preserves and normalises
 * the selection so the load, dirty, save, and draft paths carry it unchanged.
 */

export const MEDIA_TASK_CONFIG_KEYS = Object.freeze([
  'media_task_handler',
  'media_task_presets',
  'media_task_gpu_profiles',
  'media_task_defaults',
  'media_task_reference_limit',
])

const OVERRIDE_KEYS = Object.freeze(['media_task_presets', 'media_task_gpu_profiles'])

function hasOwn(value, key) {
  return Object.prototype.hasOwnProperty.call(value || {}, key)
}

function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

export function normalizeMediaTaskHandler(value) {
  return typeof value === 'string' ? value.trim() : ''
}

/** Override maps are `{kind_id: preset_id | gpu_profile_id}`. */
export function normalizeMediaTaskOverrides(value) {
  const overrides = {}
  if (!isRecord(value)) return overrides
  for (const [kind, choice] of Object.entries(value)) {
    const id = typeof choice === 'string' ? choice.trim() : ''
    if (kind && id) overrides[kind] = id
  }
  return overrides
}

/** Default generation parameters preserve manifest scalar/array value types. */
export function normalizeTaskDefaults(value) {
  const defaults = {}
  if (!isRecord(value)) return defaults
  for (const [key, item] of Object.entries(value)) {
    if (!key || item == null) continue
    defaults[key] = Array.isArray(item) ? [...item] : item
  }
  return defaults
}

export function normalizeReferenceLimit(value) {
  return Number.isInteger(value) && value >= 0 ? value : null
}

/**
 * Media-task keys as returned by GET /config. Keys the API did not send stay
 * absent so legacy configs keep their exact working shape.
 */
export function mediaTaskConfigFromApi(config) {
  const result = {}
  if (!isRecord(config)) return result
  if (hasOwn(config, 'media_task_handler')) {
    result.media_task_handler = normalizeMediaTaskHandler(config.media_task_handler)
  }
  for (const key of OVERRIDE_KEYS) {
    if (hasOwn(config, key)) result[key] = normalizeMediaTaskOverrides(config[key])
  }
  if (hasOwn(config, 'media_task_defaults')) {
    result.media_task_defaults = normalizeTaskDefaults(config.media_task_defaults)
  }
  if (hasOwn(config, 'media_task_reference_limit')) {
    result.media_task_reference_limit = normalizeReferenceLimit(config.media_task_reference_limit)
  }
  return result
}

/**
 * Save and preview payload fragment. Legacy configs that never carried
 * media-task keys keep the previous payload shape. Clearing sends explicit
 * empty values so the backend drops saved handler overrides instead of
 * retaining stale ids.
 */
export function buildMediaTaskPayload(config) {
  const payload = {}
  if (!isRecord(config)) return payload
  if (hasOwn(config, 'media_task_handler')) {
    payload.media_task_handler = normalizeMediaTaskHandler(config.media_task_handler)
  }
  for (const key of OVERRIDE_KEYS) {
    if (hasOwn(config, key)) payload[key] = normalizeMediaTaskOverrides(config[key])
  }
  if (hasOwn(config, 'media_task_defaults')) {
    payload.media_task_defaults = normalizeTaskDefaults(config.media_task_defaults)
  }
  if (hasOwn(config, 'media_task_reference_limit')) {
    const limit = normalizeReferenceLimit(config.media_task_reference_limit)
    payload.media_task_reference_limit = limit
  }
  return payload
}

/**
 * Apply a change emitted by MediaTaskHandlerSettings. Handler changes arrive
 * with empty override maps so ids from the previous handler never leak into
 * the new handler's jobs.
 */
export function applyMediaTaskConfig(config, next) {
  if (!isRecord(config) || !isRecord(next)) return
  config.media_task_handler = normalizeMediaTaskHandler(next.handler)
  config.media_task_presets = normalizeMediaTaskOverrides(next.presets)
  config.media_task_gpu_profiles = normalizeMediaTaskOverrides(next.gpuProfiles)
}
