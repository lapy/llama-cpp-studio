const MAX_ESTIMATE_MIB = 4194304

/**
 * Validate editable alias and VRAM-estimate rows before a settings save.
 * Partially filled rows must be corrected or removed, never silently dropped.
 */
export function validateProxyDraftRows(aliasRows, vramRows) {
  const aliases = new Set()
  for (const row of aliasRows || []) {
    const alias = String(row?.alias || '').trim()
    const targets = String(row?.targets || '')
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean)
    if (!alias && !targets.length) continue
    if (!alias) return 'Every alias needs a name.'
    if (!targets.length) return `Alias "${alias}" needs at least one target model.`
    const key = alias.toLowerCase()
    if (aliases.has(key)) return 'Alias names must be unique.'
    aliases.add(key)
  }

  const estimates = new Set()
  for (const row of vramRows || []) {
    const model = String(row?.model || '').trim()
    const rawMib = row?.mib
    const hasMib = rawMib !== null && rawMib !== undefined && rawMib !== ''
    if (!model && !hasMib) continue
    if (!model) return 'Choose a model for every VRAM estimate row.'
    if (estimates.has(model)) return `Only one VRAM estimate is allowed for ${model}.`
    estimates.add(model)
    const mib = Number(rawMib)
    if (!hasMib || !Number.isFinite(mib) || mib < 1 || mib > MAX_ESTIMATE_MIB) {
      return `Enter a MiB estimate between 1 and ${MAX_ESTIMATE_MIB.toLocaleString()} for ${model}.`
    }
  }
  return ''
}
