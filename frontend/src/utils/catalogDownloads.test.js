import { describe, it, expect } from 'vitest'
import { findCatalogDownloadedModelIn, markMediaWeightsInstalled } from './catalogDownloads.js'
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

  it('matches media weight recipes to their task-generation model record', () => {
    const taskModel = {
      id: 'taskgen-fixture-minimax_h3_image',
      task_generation: { managed: true, catalog_id: 'minimax_h3_image' },
    }
    const result = {
      provider: 'media_weights',
      metadata: { raw: { catalog_id: 'minimax_h3_image' } },
    }
    const variant = { id: 'minimax_h3_image', model_id: taskModel.id }
    expect(findCatalogDownloadedModelIn([taskModel], [], result, variant)).toBe(taskModel)
    expect(
      findCatalogDownloadedModelIn(
        [],
        [],
        { ...result, metadata: { raw: {} } },
        {
          ...variant,
          installed: true,
        },
      ),
    ).toEqual({ id: taskModel.id, task_generation: {} })
    expect(
      findCatalogDownloadedModelIn(
        [],
        [],
        { ...result, metadata: { raw: {} } },
        {
          ...variant,
          installed: false,
        },
      ),
    ).toBeNull()
  })

  it('marks a media variant downloaded after its install task completes', () => {
    const variant = { id: 'minimax_h3_image', installed: false, files: [{}, {}, {}, {}] }
    const result = {
      provider: 'media_weights',
      provider_item_id: 'fixture--minimax_h3_image',
      metadata: { installed: false, missing_files: 4, files_present: 0, files_total: 4 },
      install_variants: [variant],
    }
    expect(
      markMediaWeightsInstalled([result], {
        metadata: {
          provider_item_id: 'fixture--minimax_h3_image',
          bundle_id: 'minimax_h3_image',
        },
      }),
    ).toBe(true)
    expect(variant.installed).toBe(true)
    expect(variant.missing_files).toBe(0)
    expect(result.metadata.installed).toBe(true)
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
