import { describe, expect, it } from 'vitest'

import markCat from '@/assets/engine-logos/cat-mark.png'
import markCatrt from '@/assets/engine-logos/catrt-mark.png'
import markIk from '@/assets/engine-logos/ik-mark.svg'
import markLlama from '@/assets/engine-logos/llama-mark.svg'
import markLmd from '@/assets/engine-logos/lmd-mark.svg'
import markMx from '@/assets/engine-logos/mx-mark.png'
import markNif from '@/assets/engine-logos/nif-mark.svg'
import markSg from '@/assets/engine-logos/sg-mark.svg'
import markSloth from '@/assets/engine-logos/sloth-mark.png'
import markVe from '@/assets/engine-logos/ve-mark.png'

import { presentationForEngine, ENGINE_DESCRIPTORS } from '../registry'

describe('presentationForEngine', () => {
  it('falls back to the declared ui_kind for a server-only engine', () => {
    const presentation = presentationForEngine('brand_new_engine', [
      { id: 'brand_new_engine', label: 'Brand New', ui_kind: 'native' },
    ])
    expect(presentation.label).toBe('Brand New')
    expect(presentation.generic).toBe(true)
    expect(presentation.card.subtitle).toBe('Native GGUF server.')
    expect(presentation.card.mark.icon).toBe('pi pi-microchip')
  })

  it('uses the generic mark when the server has no ui_kind', () => {
    const presentation = presentationForEngine('another_engine', [
      { id: 'another_engine', label: 'Another' },
    ])
    expect(presentation.label).toBe('Another')
    expect(presentation.icon).toBe('pi-server')
    expect(presentation.generic).toBe(true)
  })

  it('keeps the local descriptor for a shipped engine', () => {
    expect(presentationForEngine('llama_cpp', [])).toBe(ENGINE_DESCRIPTORS.llama_cpp)
  })

  it('maps the rust_native ui_kind to its bolt card presentation', () => {
    const presentation = presentationForEngine('catrt_fixture', [
      { id: 'catrt_fixture', label: 'CatRT Fixture', ui_kind: 'rust_native' },
    ])
    expect(presentation.label).toBe('CatRT Fixture')
    expect(presentation.icon).toBe('pi-bolt')
    expect(presentation.card.subtitle).toBe('Rust + AOT CUDA SM70 on Tesla V100.')
    expect(presentation.card.mark.icon).toBe('pi pi-bolt')
  })

  it('renders Project Maya as its own declared presentation family', () => {
    const presentation = presentationForEngine('maya', [
      { id: 'maya', label: 'Project Maya', ui_kind: 'maya' },
    ])
    expect(presentation.label).toBe('Project Maya')
    expect(presentation.generic).toBe(true)
    expect(presentation.card.subtitle).toBe('Multi-model native suite via its Python HTTP API.')
    expect(presentation.card.mark.icon).toBe('pi pi-sparkles')
  })

  it('uses each published upstream mark, with a monogram fallback for audio.cpp', () => {
    const images = {
      llama_cpp: markLlama,
      ik_llama: markIk,
      unsloth_llama: markSloth,
      lmdeploy: markLmd,
      '1cat_vllm': markCat,
      sglang: markSg,
      sglang_v100: markSg,
      sglang_sxm2: markSg,
      vllm: markVe,
    }
    for (const [engineId, image] of Object.entries(images)) {
      expect(ENGINE_DESCRIPTORS[engineId].card.mark.image, engineId).toBe(image)
    }
    expect(ENGINE_DESCRIPTORS.audio_cpp.card.mark).toMatchObject({ text: 'A' })
  })

  it('gives the remaining server-described engine families their upstream marks', () => {
    const cases = [
      ['1catrt', 'rust_native', markCatrt],
      ['maya', 'maya', markMx],
      ['ninfer_all', 'ninfer', markNif],
      ['revolta', 'venv', markCat],
    ]
    for (const [id, ui_kind, image] of cases) {
      const presentation = presentationForEngine(id, [{ id, label: id, ui_kind }])
      expect(presentation.card.mark.image, id).toBe(image)
    }
    expect(
      presentationForEngine('another_venv', [{ id: 'another_venv', ui_kind: 'venv' }]).card.mark
        .image,
    ).toBeUndefined()
  })
})
