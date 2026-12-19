import { describe, it, expect } from 'vitest'
import { findCatalogDownloadedModelIn } from './catalogDownloads.js'
import {
  catalogFormatLabel,
  catalogInstallMethodHint,
  catalogInstallMethodLabel,
  catalogProviderLabel,
  catalogSourceUrl,
} from './modelSearchPresentation.js'

describe('findCatalogDownloadedModelIn', () => {
  it('matches a manifest catalog model by catalog provider and key', () => {
    const models = [
      {
        id: 'ninfer_all--demo',
        quantization: 'demo',
        artifact: { catalog_provider: 'ninfer_all', catalog_key: 'demo' },
      },
    ]
    const result = { provider: 'ninfer_all', artifact_format: 'ninfer' }
    const variant = { id: 'demo', model_id: 'ninfer_all--demo' }
    expect(findCatalogDownloadedModelIn(models, [], result, variant)).toBe(models[0])
    expect(
      findCatalogDownloadedModelIn(
        models,
        [],
        { provider: 'ninfer_all' },
        { id: 'other', model_id: 'ninfer_all--other' },
      ),
    ).toBeNull()
  })

  it('keeps Hugging Face matching intact', () => {
    const gguf = { huggingface_id: 'org/model', quantization: 'Q4_K_M' }
    expect(
      findCatalogDownloadedModelIn(
        [gguf],
        [],
        { provider: 'huggingface', source: { id: 'org/model' }, artifact_format: 'gguf' },
        { id: 'Q4_K_M', files: ['model-Q4_K_M.gguf'] },
      ),
    ).toBe(gguf)
    const bundle = { huggingface_id: 'org/safetensors' }
    expect(
      findCatalogDownloadedModelIn(
        [],
        [bundle],
        {
          provider: 'huggingface',
          source: { id: 'org/safetensors' },
          artifact_format: 'safetensors',
        },
        { id: 'default' },
      ),
    ).toBe(bundle)
  })
})

describe('manifest catalog presentation helpers', () => {
  const result = {
    provider: 'ninfer_all',
    provider_item_id: 'qwen38-27b',
    artifact_format: 'ninfer',
    metadata: { provider_label: 'NInfer-All' },
    source: { url: 'https://huggingface.co/org/repo' },
  }
  const variant = {
    method: 'direct',
    method_label: 'Pinned HF',
    method_hint: 'Downloads the pinned .ninfer files.',
  }

  it('labels NInfer artifacts and manifest providers', () => {
    expect(catalogFormatLabel(result)).toBe('NInfer')
    expect(catalogProviderLabel(result)).toBe('NInfer-All')
    expect(catalogProviderLabel({ provider: 'huggingface' })).toBe('Hugging Face')
    expect(catalogSourceUrl(result)).toBe('https://huggingface.co/org/repo')
  })

  it('shows the declared method label and hint for non-audio catalogs', () => {
    expect(catalogInstallMethodLabel(result, variant)).toBe('Pinned HF')
    expect(catalogInstallMethodHint(result, variant)).toBe('Downloads the pinned .ninfer files.')
  })
})
