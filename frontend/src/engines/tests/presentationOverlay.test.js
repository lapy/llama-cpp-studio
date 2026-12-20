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
})
