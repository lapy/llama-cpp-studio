import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'

import ModelConfigNamesSummary from './ModelConfigNamesSummary.vue'

const RouterLinkStub = {
  props: ['to'],
  template: '<a class="router-link-stub" :data-to="JSON.stringify(to)"><slot /></a>',
}

const ButtonStub = {
  props: ['label', 'icon', 'size', 'text', 'disabled'],
  emits: ['click'],
  template:
    '<button type="button" :data-label="label" :disabled="disabled" @click="$emit(`click`)">{{ label }}</button>',
}

const InputTextStub = {
  props: ['modelValue', 'placeholder'],
  emits: ['update:modelValue'],
  template:
    '<input :value="modelValue" :placeholder="placeholder" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

const RequestAliasesEditorStub = {
  props: ['modelValue', 'baseName'],
  emits: ['update:modelValue', 'validity'],
  template: '<div class="request-aliases-stub" />',
}

function mountSummary(props = {}) {
  return mount(ModelConfigNamesSummary, {
    props: {
      model: {
        id: 'org/model-GGUF',
        display_name: 'Assistant Model',
        base_model_name: 'assistant-base',
        huggingface_id: 'org/model',
      },
      modelAlias: '',
      swapAliases: [],
      setParamsById: [],
      stableModelId: '',
      ...props,
    },
    global: {
      stubs: {
        RouterLink: RouterLinkStub,
        Button: ButtonStub,
        InputText: InputTextStub,
        RequestAliasesEditor: RequestAliasesEditorStub,
        PageSection: {
          props: ['title', 'description'],
          template: '<section><h2>{{ title }}</h2><slot /></section>',
        },
      },
    },
  })
}

describe('ModelConfigNamesSummary', () => {
  it('explains the catalog identity, stable runtime id and routing names in one panel', () => {
    const wrapper = mountSummary({
      modelAlias: 'Assistant',
      swapAliases: ['chat', 'CHAT', 'app'],
      setParamsById: [
        { sub_id: 'thinking', params: { thinking_effort: 'low', temperature: 0.2 } },
        { sub_id: '', params: {} },
      ],
      stableModelId: 'studio-assistant',
    })

    expect(wrapper.get('h2').text()).toBe('Names & routing')
    const text = wrapper.text()
    expect(text).toContain('Assistant Model')
    expect(text).toContain('org/model-GGUF')
    expect(text).toContain('studio-assistant')
    // The saved alias is normalized to the name clients receive.
    expect(text).toContain('assistant')
    expect(text).toContain('Ordinary aliases')
    expect(text).toContain('chat')
    expect(text).toContain('app')
    expect(text).toContain('assistant:thinking')

    const proxyLink = wrapper
      .findAll('a.router-link-stub')
      .find((link) => link.text() === 'Open routing settings')
    expect(JSON.parse(proxyLink.attributes('data-to'))).toEqual({
      path: '/proxy',
      query: { tab: 'settings' },
    })
    expect(wrapper.text()).toContain('multi-target aliases dispatch round-robin')
  })

  it('offers the next step when no primary API name or aliases exist yet', () => {
    const wrapper = mountSummary()

    expect(wrapper.text()).toContain('Assigned the first time this model starts')
    expect(wrapper.text()).toContain('Leave empty to address this model by its stable runtime id')
    expect(wrapper.text()).toContain('No additional ordinary aliases are saved')
    expect(wrapper.text()).toContain('No routable name is published yet')
    expect(wrapper.text()).toContain('Open in Models')
  })

  it('edits the primary alias and ordinary aliases through v-model emits', async () => {
    const wrapper = mountSummary({ modelAlias: 'assistant', swapAliases: ['chat'] })

    const primary = wrapper.get('input[aria-label="Primary API name"]')
    await primary.setValue('Renamed Model')
    expect(wrapper.emitted('update:modelAlias')?.at(-1)).toEqual(['Renamed Model'])

    const newAlias = wrapper.get('input[aria-label="New ordinary alias"]')
    await newAlias.setValue('support')
    await wrapper.get('form').trigger('submit')
    expect(wrapper.emitted('update:swapAliases')?.at(-1)).toEqual([['chat', 'support']])

    const remove = wrapper.get('button[aria-label="Remove ordinary alias chat"]')
    await remove.trigger('click')
    expect(wrapper.emitted('update:swapAliases')?.at(-1)).toEqual([[]])
  })

  it('rejects duplicate ordinary aliases with a visible message', async () => {
    const wrapper = mountSummary({ modelAlias: 'assistant', swapAliases: ['chat'] })

    await wrapper.get('input[aria-label="New ordinary alias"]').setValue('CHAT')
    await wrapper.get('form').trigger('submit')

    expect(wrapper.emitted('update:swapAliases')).toBeUndefined()
    expect(wrapper.get('[role="alert"]').text()).toContain('already an ordinary alias')
  })

  it('forwards request-alias edits and validity', async () => {
    const wrapper = mountSummary()
    const editor = wrapper.getComponent(RequestAliasesEditorStub)
    const rows = [{ sub_id: 'fast', params: {} }]
    editor.vm.$emit('update:modelValue', rows)
    editor.vm.$emit('validity', false)

    expect(wrapper.emitted('update:setParamsById')?.at(-1)).toEqual([rows])
    expect(wrapper.emitted('validity')?.at(-1)).toEqual([false])
  })
})
