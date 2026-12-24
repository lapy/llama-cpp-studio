export const MODEL_NAME_KEYS = Object.freeze(['model_alias', 'swap_aliases', 'set_params_by_id'])

function cloneNameValue(value) {
  return Array.isArray(value) ? JSON.parse(JSON.stringify(value)) : value
}

export function pickModelNames(source) {
  const names = {}
  if (!source || typeof source !== 'object') return names
  for (const key of MODEL_NAME_KEYS) {
    if (Object.prototype.hasOwnProperty.call(source, key)) {
      names[key] = cloneNameValue(source[key])
    }
  }
  return names
}

export function modelNamesFromConfig(config, engine) {
  const names = pickModelNames(config)
  const section = config?.engines?.[engine]
  if (!section || typeof section !== 'object') return names
  for (const key of MODEL_NAME_KEYS) {
    if (
      !Object.prototype.hasOwnProperty.call(names, key) &&
      Object.prototype.hasOwnProperty.call(section, key)
    ) {
      names[key] = cloneNameValue(section[key])
    }
  }
  return names
}

export function withoutModelNames(section) {
  if (!section || typeof section !== 'object') return {}
  const copy = JSON.parse(JSON.stringify(section))
  for (const key of MODEL_NAME_KEYS) delete copy[key]
  return copy
}

export function stripEngineNames(engines) {
  const result = {}
  if (!engines || typeof engines !== 'object') return result
  for (const [engine, section] of Object.entries(engines)) {
    result[engine] = withoutModelNames(section)
  }
  return result
}
