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
          template:
            '<section><h2>{{ title }}</h2><p class="page-section-description">{{ description }}</p><slot /></section>',
        },
      },
    },
  })
}

function groups(wrapper) {
  return wrapper.findAll('section.names-group')
}

describe('ModelConfigNamesSummary', () => {
  it('orders client-facing names before technical identifiers and gateway routing', () => {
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
    expect(wrapper.get('.page-section-description').text()).toBe(
      'Every name this model can answer to, how it is stored, and the control that changes it.',
    )

    const sections = groups(wrapper)
    expect(sections).toHaveLength(3)
    expect(sections.map((group) => group.get('h3').text())).toEqual([
      'Client-facing names',
      'Technical identifiers',
      'Gateway routing aliases',
    ])
    // Every group is labelled by its own heading.
    for (const group of sections) {
      const headingId = group.attributes('aria-labelledby')
      expect(headingId).toBeTruthy()
      expect(wrapper.get(`#${headingId}`).text()).toBe(group.get('h3').text())
    }
    const headingTexts = wrapper.findAll('h1, h2, h3, h4').map((heading) => heading.text())
    expect(new Set(headingTexts).size).toBe(headingTexts.length)

    const [client, technical] = sections
    expect(client.findAll('dt').map((term) => term.text())).toEqual([
      'Primary API name',
      'Ordinary aliases',
    ])
    const clientHtml = client.html()
    expect(clientHtml.indexOf('Primary API name')).toBeLessThan(
      clientHtml.indexOf('Ordinary aliases'),
    )
    expect(client.findComponent(RequestAliasesEditorStub).exists()).toBe(true)
    expect(client.text()).toContain('shared by every engine')
    expect(client.text()).toContain('model-level swap_aliases')
    expect(clientHtml.indexOf('Ordinary aliases')).toBeLessThan(
      clientHtml.indexOf('request-aliases-stub'),
    )

    // Technical identifiers stay in the secondary group, not in the client group.
    expect(client.text()).not.toContain('Catalog identity')
    expect(technical.text()).toContain('Catalog identity')
    expect(technical.text()).toContain('Stable runtime id')
  })

  it('keeps the read-only identifiers in a collapsed disclosure with the Models link', () => {
    const wrapper = mountSummary({
      modelAlias: 'Assistant',
      stableModelId: 'studio-assistant',
    })

    const details = wrapper.get('details.names-idents')
    expect(details.attributes('open')).toBeUndefined()
    expect(details.get('summary').text()).toContain('Catalog identity and stable runtime id')
    expect(details.get('summary').text()).toContain('Read-only')

    const text = details.text()
    expect(text).toContain('Assistant Model')
    expect(text).toContain('org/model-GGUF')
    expect(text).toContain('studio-assistant')
    expect(text).toContain('Inference clients never send this name')

    const openInModels = details
      .findAll('a.router-link-stub')
      .find((link) => link.text() === 'Open in Models')
    expect(openInModels).toBeTruthy()
    expect(JSON.parse(openInModels.attributes('data-to'))).toBe('/models')
    expect(groups(wrapper)[1].find('details.names-idents').exists()).toBe(true)
  })

  it('keeps gateway routing aliases last and visually separate from the model config', () => {
    const wrapper = mountSummary({
      modelAlias: 'Assistant',
      swapAliases: ['chat', 'app'],
      setParamsById: [
        { sub_id: 'thinking', params: { thinking_effort: 'low' } },
        { sub_id: '', params: {} },
      ],
      stableModelId: 'studio-assistant',
    })

    const routing = groups(wrapper)[2]
    expect(routing.get('h3').text()).toBe('Gateway routing aliases')
    expect(routing.text()).toContain('multi-target aliases dispatch round-robin')
    expect(routing.text()).toContain('Names the gateway can route here')
    expect(routing.findAll('.names-chip').map((chip) => chip.text())).toEqual([
      'assistant',
      'studio-assistant',
      'chat',
      'app',
      'assistant:thinking',
    ])

    const proxyLink = routing
      .findAll('a.router-link-stub')
      .find((link) => link.text() === 'Open routing settings')
    expect(proxyLink).toBeTruthy()
    expect(JSON.parse(proxyLink.attributes('data-to'))).toEqual({
      path: '/proxy',
      query: { tab: 'settings' },
    })
  })

  it('offers the next step when no primary API name or aliases exist yet', () => {
    const wrapper = mountSummary()

    expect(wrapper.text()).toContain('Assigned the first time this model starts')
    expect(wrapper.text()).toContain('Leave empty to address this model by its stable runtime id')
    expect(wrapper.text()).toContain('No additional ordinary aliases are saved')
    expect(wrapper.text()).toContain('No routable name is published yet')
    expect(wrapper.text()).toContain('Open in Models')
    expect(wrapper.get('details.names-idents').attributes('open')).toBeUndefined()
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

  it('forwards request-alias edits and validity from the client-facing group', async () => {
    const wrapper = mountSummary({ stableModelId: 'studio-assistant' })
    const client = groups(wrapper)[0]
    const editor = client.getComponent(RequestAliasesEditorStub)
    expect(editor.props('baseName')).toBe('studio-assistant')

    const rows = [{ sub_id: 'fast', params: {} }]
    editor.vm.$emit('update:modelValue', rows)
    editor.vm.$emit('validity', false)

    expect(wrapper.emitted('update:setParamsById')?.at(-1)).toEqual([rows])
    expect(wrapper.emitted('validity')?.at(-1)).toEqual([false])
  })
})
