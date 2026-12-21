import { describe, expect, it } from 'vitest'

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
      llama_cpp: '/engine-logos/llama-mark.svg',
      ik_llama: '/engine-logos/ik-mark.svg',
      unsloth_llama: '/engine-logos/sloth-mark.png',
      lmdeploy: '/engine-logos/lmd-mark.svg',
      '1cat_vllm': '/engine-logos/cat-mark.png',
      sglang: '/engine-logos/sg-mark.svg',
      sglang_v100: '/engine-logos/sg-mark.svg',
      sglang_sxm2: '/engine-logos/sg-mark.svg',
      vllm: '/engine-logos/ve-mark.png',
    }
    for (const [engineId, image] of Object.entries(images)) {
      expect(ENGINE_DESCRIPTORS[engineId].card.mark.image, engineId).toBe(image)
    }
    expect(ENGINE_DESCRIPTORS.audio_cpp.card.mark).toMatchObject({ text: 'A' })
  })

  it('gives the remaining server-described engine families their upstream marks', () => {
    const cases = [
      ['1catrt', 'rust_native', '/engine-logos/catrt-mark.png'],
      ['maya', 'maya', '/engine-logos/mx-mark.png'],
      ['ninfer_all', 'ninfer', '/engine-logos/nif-mark.svg'],
      ['revolta', 'venv', '/engine-logos/cat-mark.png'],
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
