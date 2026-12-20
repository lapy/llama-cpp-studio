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
