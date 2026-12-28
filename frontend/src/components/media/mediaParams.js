/**
 * Pure manifest-parameter helpers shared by the Media composer and its tests.
 *
 * Preset parameter specs, defaults, choices and bounds all come from the API
 * payload. Nothing here knows any engine or media kind.
 */

const PARAM_TYPES = ['enum', 'integer', 'number', 'boolean', 'string']

export function humanizeMediaKey(key) {
  const text = String(key ?? '')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  if (!text) return ''
  const [first, ...rest] = text.split(' ')
  return [first.charAt(0).toUpperCase() + first.slice(1), ...rest].join(' ')
}

function finiteNumber(value) {
  if (value === null || value === undefined || value === '') return null
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

function normalizeType(spec) {
  const raw = String(spec?.type ?? '')
    .trim()
    .toLowerCase()
  if (PARAM_TYPES.includes(raw)) return raw
  if (raw === 'int') return 'integer'
  if (raw === 'float') return 'number'
  if (raw === 'bool') return 'boolean'
  if (Array.isArray(spec?.choices) && spec.choices.length) return 'enum'
  if (typeof spec?.default === 'boolean') return 'boolean'
  if (typeof spec?.default === 'number') {
    return Number.isInteger(spec.default) ? 'integer' : 'number'
  }
  return 'string'
}

function normalizeChoices(raw) {
  let entries = raw
  if (entries && !Array.isArray(entries) && typeof entries === 'object') {
    entries = Object.entries(entries).map(([value, label]) => ({ value, label }))
  }
  if (!Array.isArray(entries)) return []
  return entries
    .map((choice) => {
      if (choice && typeof choice === 'object' && !Array.isArray(choice)) {
        const value = choice.value ?? choice.id ?? choice.key
        if (value === undefined || value === null) return null
        return { value, label: String(choice.label ?? choice.name ?? value) }
      }
      if (choice === undefined || choice === null) return null
      return { value: choice, label: String(choice) }
    })
    .filter(Boolean)
}

function normalizeSpec(raw, fallbackKey = '') {
  if (!raw || typeof raw !== 'object') return null
  const key = String(raw.key ?? raw.name ?? raw.id ?? fallbackKey ?? '').trim()
  if (!key) return null
  const type = normalizeType(raw)
  return {
    key,
    label: String(raw.label ?? '').trim() || humanizeMediaKey(key),
    type,
    default: raw.default ?? null,
    choices: type === 'enum' ? normalizeChoices(raw.choices ?? raw.options) : [],
    min: finiteNumber(raw.min ?? raw.minimum ?? raw.min_value),
    max: finiteNumber(raw.max ?? raw.maximum ?? raw.max_value),
    step: finiteNumber(raw.step),
    min_length: finiteNumber(raw.min_length),
    max_length: finiteNumber(raw.max_length),
    description: String(raw.description ?? '').trim(),
    placeholder: String(raw.placeholder ?? ''),
    unit: raw.unit == null || raw.unit === '' ? null : String(raw.unit),
    required: raw.required === true,
  }
}

/**
 * Normalize `preset.params` to an ordered array of complete parameter specs.
 * The documented payload is an array; a keyed map is accepted defensively so
 * a manifest projection change cannot silently drop fields.
 */
export function normalizeMediaParamSpecs(params) {
  if (!params) return []
  if (Array.isArray(params)) {
    return params.map((spec, index) => normalizeSpec(spec, `param_${index}`)).filter(Boolean)
  }
  if (typeof params === 'object') {
    return Object.entries(params)
      .map(([key, spec]) => normalizeSpec(spec, key))
      .filter(Boolean)
  }
  return []
}

/**
 * Resolve initial parameter values for a preset: kind defaults from each spec,
 * overridden by `preset.defaults` (the manifest projection's preset override).
 */
export function resolvePresetParamValues(preset) {
  const specs = normalizeMediaParamSpecs(preset?.params)
  const overrides =
    preset?.defaults && typeof preset.defaults === 'object' && !Array.isArray(preset.defaults)
      ? preset.defaults
      : {}
  const nested =
    overrides.params && typeof overrides.params === 'object' && !Array.isArray(overrides.params)
      ? overrides.params
      : null
  const values = {}
  for (const spec of specs) {
    const source =
      nested && Object.prototype.hasOwnProperty.call(nested, spec.key) ? nested : overrides
    values[spec.key] = Object.prototype.hasOwnProperty.call(source, spec.key)
      ? source[spec.key]
      : spec.default
  }
  return values
}

/**
 * Hydrate parameter values from a completed job's persisted params. Missing
 * manifest parameters fall back to the current preset's defaults; extra job
 * fields (prompt, ref_asset_ids, retired params) are ignored here.
 */
export function resolveReusedParamValues(preset, jobParams) {
  const specs = normalizeMediaParamSpecs(preset?.params)
  const source =
    jobParams && typeof jobParams === 'object' && !Array.isArray(jobParams) ? jobParams : {}
  const nested =
    source.params && typeof source.params === 'object' && !Array.isArray(source.params)
      ? source.params
      : null
  const values = {}
  for (const spec of specs) {
    if (Object.prototype.hasOwnProperty.call(source, spec.key)) {
      values[spec.key] = source[spec.key]
    } else if (nested && Object.prototype.hasOwnProperty.call(nested, spec.key)) {
      values[spec.key] = nested[spec.key]
    } else {
      values[spec.key] = spec.default
    }
  }
  return values
}

function isEmptyValue(value) {
  return value === null || value === undefined || value === ''
}

function rangeError(spec, min, max) {
  if (min !== null && max !== null) return `Enter a value between ${min} and ${max}.`
  if (min !== null) return `Enter a value of at least ${min}.`
  if (max !== null) return `Enter a value of at most ${max}.`
  return ''
}

/**
 * Validate one parameter value against the manifest spec.
 * Returns an empty string when valid, otherwise an accessible error message.
 */
export function validateMediaParam(spec, value) {
  if (!spec) return ''
  if (spec.type === 'enum') {
    if (isEmptyValue(value)) return 'Choose an option.'
    const matches = (spec.choices || []).some((choice) => String(choice.value) === String(value))
    return matches ? '' : 'Choose one of the available options.'
  }
  if (spec.type === 'integer' || spec.type === 'number') {
    if (isEmptyValue(value)) {
      return spec.type === 'integer' ? 'Enter a whole number.' : 'Enter a number.'
    }
    const parsed = typeof value === 'number' ? value : Number(String(value).trim())
    if (!Number.isFinite(parsed)) {
      return spec.type === 'integer' ? 'Enter a whole number.' : 'Enter a number.'
    }
    if (spec.type === 'integer' && !Number.isInteger(parsed)) return 'Enter a whole number.'
    if (spec.min !== null && parsed < spec.min) {
      return rangeError(spec, spec.min, spec.max) || `Enter a value of at least ${spec.min}.`
    }
    if (spec.max !== null && parsed > spec.max) {
      return rangeError(spec, spec.min, spec.max) || `Enter a value of at most ${spec.max}.`
    }
    return ''
  }
  if (spec.type === 'boolean') {
    return value === null || value === undefined ? 'Choose on or off.' : ''
  }
  const text = value === null || value === undefined ? '' : String(value)
  if (spec.required && text.trim() === '') return 'Enter a value.'
  if (spec.max_length !== null && text.length > spec.max_length) {
    return `Use at most ${spec.max_length} characters.`
  }
  if (spec.min_length !== null && text.length > 0 && text.length < spec.min_length) {
    return `Use at least ${spec.min_length} characters.`
  }
  return ''
}

/** Validate every manifest parameter and return only the errors, keyed by param. */
export function collectParamErrors(specs, values) {
  const errors = {}
  for (const spec of specs || []) {
    const message = validateMediaParam(spec, values?.[spec.key])
    if (message) errors[spec.key] = message
  }
  return errors
}

/** Convert an editor value to the typed value submitted to the job API. */
export function normalizeParamValueForSubmit(spec, value) {
  if (!spec) return value
  if (spec.type === 'integer' || spec.type === 'number') {
    if (isEmptyValue(value)) return value
    const parsed = typeof value === 'number' ? value : Number(String(value).trim())
    return Number.isFinite(parsed) ? parsed : value
  }
  if (spec.type === 'boolean') return Boolean(value)
  if (spec.type === 'enum') {
    const match = (spec.choices || []).find((choice) => String(choice.value) === String(value))
    return match ? match.value : value
  }
  return value
}

/** Build the `params` object for `POST /api/media/jobs` from editor state. */
export function buildMediaJobParams(specs, values) {
  const params = {}
  for (const spec of specs || []) {
    params[spec.key] = normalizeParamValueForSubmit(spec, values?.[spec.key])
  }
  return params
}

/** Resolve prompt limits/labels from the preset's API payload without defaults. */
export function resolvePromptSpec(preset) {
  const raw = preset?.prompt && typeof preset.prompt === 'object' ? preset.prompt : {}
  const rawMax = finiteNumber(raw.max_length ?? raw.maxLength)
  const maxLength = rawMax !== null && rawMax >= 1 ? Math.floor(rawMax) : null
  return {
    label: String(raw.label ?? '').trim() || 'Prompt',
    required: raw.required !== false,
    maxLength,
    placeholder: String(raw.placeholder ?? '').trim() || 'Describe what you want to generate…',
  }
}

/** Resolve how many reference images the preset accepts (0 hides the control). */
export function resolveReferenceLimit(preset) {
  const raw = preset?.max_reference_images ?? preset?.references?.max ?? 0
  const parsed = Number(raw)
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : 0
}

/** Build the `ref_asset_ids` list from the composer's reference asset entries. */
export function referenceAssetIds(references) {
  return (Array.isArray(references) ? references : [])
    .map((item) => (typeof item === 'string' ? item : item?.asset_id))
    .filter((id) => typeof id === 'string' && id.trim() !== '')
}
