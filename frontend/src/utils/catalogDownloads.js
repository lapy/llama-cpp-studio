/**
 * Pure matching helpers between normalized catalog variants and the local
 * model library. Keeping them out of ModelSearch makes the downloaded-state
 * rules independently testable and leaves the view within its size budget.
 */

function catalogHfId(result) {
  if (result?.provider === 'huggingface') {
    return result.source?.id || String(result.provider_item_id || '').split(':')[0] || ''
  }
  return result?.modelId || result?.id || ''
}

/**
 * Find the library quantization/target for one catalog result variant.
 *
 * Hugging Face results match their repo/quantization or filename;
 * definition-declared manifest catalogs match the artifact's recorded catalog
 * provider/key (or the stable model id). Audio package matching stays in the
 * audio-specific branch owned by ModelSearch.
 */
export function findCatalogDownloadedModelIn(models, safetensorsModels, result, variant) {
  if (!result || !variant) return null
  const allModels = Array.isArray(models) ? models : []
  if (result.provider === 'media_weights') {
    const catalogId = String(result.metadata?.raw?.catalog_id || variant.id || '')
    const found =
      allModels.find((model) => {
        const marker = model?.task_generation
        if (!marker || typeof marker !== 'object') return false
        if (marker.catalog_id === catalogId) return true
        return Boolean(variant.model_id && model.id === variant.model_id)
      }) || null
    if (found) return found
    // Files can be complete while the library list has not refreshed yet.
    return variant.installed
      ? { id: variant.model_id || result.metadata?.model_id || catalogId, task_generation: {} }
      : null
  }
  if (result.provider === 'huggingface') {
    const hfId = catalogHfId(result)
    if (!hfId) return null
    if (result.artifact_format === 'safetensors') {
      return (
        (Array.isArray(safetensorsModels) ? safetensorsModels : []).find(
          (model) => model.huggingface_id === hfId,
        ) || null
      )
    }
    return (
      allModels.find(
        (model) =>
          model.huggingface_id === hfId &&
          (model.quantization === variant.id ||
            model.quantization === variant.label ||
            (Array.isArray(variant.files) &&
              variant.files.some((file) => {
                const name = typeof file === 'string' ? file : file?.filename
                return name && model.filename === name
              }))),
      ) || null
    )
  }
  const provider = String(result.provider || '')
  const variantId = String(variant.id || '')
  return (
    allModels.find((model) => {
      const artifact = model?.artifact && typeof model.artifact === 'object' ? model.artifact : {}
      const sameProvider =
        (provider && artifact.catalog_provider === provider) ||
        (provider && model?.source?.provider === provider)
      if (!sameProvider) return false
      return (
        (variantId && artifact.catalog_key === variantId) ||
        (variantId && model.quantization === variantId) ||
        (variant.model_id && model.id === variant.model_id)
      )
    }) || null
  )
}

/**
 * After a media weights download completes, flip the visible Search variant
 * to downloaded immediately (the normal model refresh will find the new
 * task-generation model record for Configure).
 */
export function markMediaWeightsInstalled(results, task) {
  const itemKey = String(task?.metadata?.provider_item_id || '')
  const bundleId = String(task?.metadata?.bundle_id || task?.metadata?.variant_id || '')
  let changed = false
  for (const result of Array.isArray(results) ? results : []) {
    if (result?.provider !== 'media_weights') continue
    if (itemKey && result.provider_item_id !== itemKey) continue
    for (const variant of result.install_variants || []) {
      if (bundleId && variant.id !== bundleId) continue
      variant.installed = true
      variant.missing_files = 0
      variant.installed_files = (variant.files || []).length
      changed = true
    }
    if (changed && result.metadata) {
      result.metadata.installed = true
      result.metadata.missing_files = 0
      result.metadata.files_present = result.metadata.files_total
    }
  }
  return changed
}
