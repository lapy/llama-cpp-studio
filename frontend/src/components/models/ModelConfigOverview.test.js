import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import { presentationForEngine } from '@/engines/registry'
import ModelConfigOverview from './ModelConfigOverview.vue'

const PageSection = {
  props: ['title'],
  template: '<section><slot name="meta" /><slot /></section>',
}

function mountOverview(engineOptions) {
  return mount(ModelConfigOverview, {
    props: {
      model: { base_model_name: 'NemoChonk', format: 'safetensors' },
      config: { engine: engineOptions[0].value },
      engineOptions,
    },
    global: {
      directives: { tooltip: () => {} },
      stubs: {
        PageSection,
        Tag: { props: ['value'], template: '<span>{{ value }}</span>' },
        Button: { template: '<button><slot /></button>' },
        Select: { template: '<select />' },
      },
    },
  })
}

describe('ModelConfigOverview engine picker', () => {
  it('uses server-described engine presentation for logos and icon fallbacks', () => {
    const engines = [
      {
        value: '1catrt',
        label: '1CatRT',
        descriptor: { id: '1catrt', label: '1CatRT', ui_kind: 'rust_native' },
      },
      {
        value: 'revolta',
        label: 'ReVolta',
        descriptor: { id: 'revolta', label: 'ReVolta', ui_kind: 'venv' },
      },
      {
        value: 'llama_cpp',
        label: 'llama.cpp',
        descriptor: { id: 'llama_cpp', label: 'llama.cpp', ui_kind: 'native' },
      },
      {
        value: 'unknown_venv',
        label: 'Unknown venv',
        descriptor: { id: 'unknown_venv', label: 'Unknown venv', ui_kind: 'venv' },
      },
    ]
    const wrapper = mountOverview(engines)
    const items = wrapper.findAll('.engine-option')
    expect(items).toHaveLength(engines.length)

    for (const [index, engine] of engines.slice(0, 3).entries()) {
      const expected = presentationForEngine(engine.value, [engine.descriptor]).card.mark
      expect(expected.image, engine.value).toBeTruthy()
      expect(items[index].get('img').attributes('src'), engine.value).toBe(expected.image)
    }

    expect(items[3].find('img').exists()).toBe(false)
    expect(items[3].find('i.pi-server').exists()).toBe(true)
  })
})
