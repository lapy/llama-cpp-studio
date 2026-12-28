import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import { ENGINE_DESCRIPTORS, presentationForEngine } from '@/engines/registry'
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
        Select: { props: ['modelValue', 'options'], template: '<select />' },
      },
    },
  })
}

describe('ModelConfigOverview engine picker', () => {
  it('uses server-described engine presentation for logos and icon fallbacks', () => {
    const localEngineId = Object.keys(ENGINE_DESCRIPTORS)[0]
    const engines = [
      {
        value: 'fixture_rust_engine',
        label: 'Fixture rust engine',
        descriptor: {
          id: 'fixture_rust_engine',
          label: 'Fixture rust engine',
          ui_kind: 'rust_native',
        },
      },
      {
        value: 'fixture_second_rust_engine',
        label: 'Second fixture rust engine',
        descriptor: {
          id: 'fixture_second_rust_engine',
          label: 'Second fixture rust engine',
          ui_kind: 'rust_native',
        },
      },
      {
        value: localEngineId,
        label: ENGINE_DESCRIPTORS[localEngineId].label,
        descriptor: { id: localEngineId, label: 'Local fixture engine', ui_kind: 'native' },
      },
      {
        value: 'fixture_venv_engine',
        label: 'Fixture venv engine',
        descriptor: { id: 'fixture_venv_engine', label: 'Fixture venv engine', ui_kind: 'venv' },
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
