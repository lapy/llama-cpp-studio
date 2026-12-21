import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import ModelConfigLaunchSettings from './ModelConfigLaunchSettings.vue'

enableAutoUnmount(afterEach)

const { toastAdd, fetchModelCompanions, fetchModels, updateModelProjector } = vi.hoisted(() => ({
  toastAdd: vi.fn(),
  fetchModelCompanions: vi.fn(),
  fetchModels: vi.fn(),
  updateModelProjector: vi.fn(),
}))

vi.mock('primevue/usetoast', () => ({ useToast: () => ({ add: toastAdd }) }))
vi.mock('@/stores/models', () => ({
  useModelStore: () => ({ fetchModelCompanions, fetchModels, updateModelProjector }),
}))

const ButtonStub = {
  props: ['label', 'icon', 'size', 'severity', 'outlined', 'text', 'rounded', 'loading', 'type'],
  emits: ['click'],
  template: '<button :data-label="label" @click="$emit(`click`)">{{ label }}</button>',
}

const InputStub = {
  props: ['modelValue', 'placeholder', 'readonly'],
  emits: ['update:modelValue'],
  template:
    '<input :value="modelValue ?? ``" :placeholder="placeholder" :readonly="readonly" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

const SelectStub = {
  props: ['modelValue', 'options', 'optionLabel', 'optionValue'],
  emits: ['update:modelValue'],
  template:
    '<select :value="modelValue" @change="$emit(`update:modelValue`, $event.target.value)"><option v-for="option in options || []" :key="option.value ?? option" :value="option.value ?? option">{{ option.label ?? option }}</option></select>',
}

const TextareaStub = {
  props: ['modelValue', 'rows'],
  emits: ['update:modelValue'],
  template:
    '<textarea :value="modelValue" @input="$emit(`update:modelValue`, $event.target.value)" />',
}

const model = {
  id: 'model-1',
  format: 'gguf',
  huggingface_id: 'org/model',
  mmproj_filename: '',
  mtp_filename: '',
  dflash_filename: '',
  dspark_filename: '',
}

function mountSettings(props = {}) {
  return mount(ModelConfigLaunchSettings, {
    props: {
      model,
      customArgs: '',
      canImportCommand: true,
      envRows: [{ row: { key: 'FOO', value: 'bar', mode: 'set' }, originalIndex: 0 }],
      cmdPreview: { dialogVisible: false, mode: 'unsaved', loading: false, unsavedLoading: false },
      ...props,
    },
    global: {
      directives: { tooltip: () => {} },
      stubs: {
        Button: ButtonStub,
        InputText: InputStub,
        Select: SelectStub,
        Textarea: TextareaStub,
      },
    },
  })
}

function headingTexts(wrapper) {
  return wrapper.findAll('.config-launch h3').map((heading) => heading.text())
}

describe('ModelConfigLaunchSettings', () => {
  beforeEach(() => {
    toastAdd.mockReset()
    fetchModelCompanions.mockReset()
    fetchModels.mockReset()
    updateModelProjector.mockReset()
    fetchModelCompanions.mockResolvedValue({
      mmproj_files: [{ filename: 'mmproj-F16.gguf', size: 7 }],
      mtp_files: [],
      dflash_files: [],
      dspark_files: [],
      engram_files: [],
    })
    fetchModels.mockResolvedValue(undefined)
    updateModelProjector.mockResolvedValue({ applied: true, message: 'Applied' })
  })

  it('orders the launch sections by importance with the command outcome first', async () => {
    const wrapper = mountSettings()
    await flushPromises()

    expect(headingTexts(wrapper)).toEqual([
      'Command',
      'Environment',
      'Custom arguments',
      'Model files',
    ])
    expect(wrapper.findAll('.config-launch h3').every((h) => h.classes('page-subheading'))).toBe(
      true,
    )

    const commandSection = wrapper.get('.launch-section')
    expect(commandSection.get('.page-subheading').text()).toBe('Command')
    expect(commandSection.text()).toContain('exact launch command')
    expect(commandSection.findAll('button').map((button) => button.text())).toEqual([
      'Live preview',
      'Saved command',
    ])

    await commandSection.findAll('button')[0].trigger('click')
    expect(wrapper.emitted('open-cmd-preview')?.at(-1)).toEqual(['unsaved'])
    await commandSection.findAll('button')[1].trigger('click')
    expect(wrapper.emitted('open-cmd-preview')?.at(-1)).toEqual(['saved'])
  })

  it('groups environment and custom arguments into the side-by-side panels', async () => {
    const wrapper = mountSettings()
    await flushPromises()

    const panels = wrapper.get('.launch-panels')
    expect(panels.findAll('h3').map((heading) => heading.text())).toEqual([
      'Environment',
      'Custom arguments',
    ])
    expect(panels.find('input[placeholder="VAR_NAME"]').exists()).toBe(true)
    expect(panels.find('textarea').exists()).toBe(true)
    expect(wrapper.get('.config-launch').element.lastElementChild.textContent).toContain(
      'Model files',
    )
  })

  it('renders the model files section last among the four companion fields', async () => {
    const wrapper = mountSettings()
    await flushPromises()

    expect(wrapper.find('#config-mmproj').exists()).toBe(true)
    expect(wrapper.findAll('.companion-field')).toHaveLength(4)
    expect(
      wrapper.findAll('.companion-field').every((field) => field.find('button').exists()),
    ).toBe(true)
    expect(wrapper.get('.config-launch').element.lastElementChild.textContent).toContain(
      'Projector (mmproj)',
    )
  })

  it('starts the Launch sections with Command when no companions are supported', async () => {
    const wrapper = mountSettings({ model: { ...model, huggingface_id: '' } })
    await flushPromises()

    expect(headingTexts(wrapper)).toEqual(['Command', 'Environment', 'Custom arguments'])
    expect(wrapper.find('#config-mmproj').exists()).toBe(false)
    expect(fetchModelCompanions).not.toHaveBeenCalled()
  })

  it('forwards environment edits and add/remove actions', async () => {
    const wrapper = mountSettings()
    await flushPromises()

    await wrapper.get('input[placeholder="VAR_NAME"]').setValue('BAR')
    expect(wrapper.emitted('update-env-row')?.at(-1)).toEqual([
      { originalIndex: 0, field: 'key', value: 'BAR' },
    ])

    await wrapper.get('input[placeholder="value"]').setValue('baz')
    expect(wrapper.emitted('update-env-row')?.at(-1)).toEqual([
      { originalIndex: 0, field: 'value', value: 'baz' },
    ])

    const addVariable = wrapper.findAll('button').find((button) => button.text() === 'Add variable')
    await addVariable.trigger('click')
    expect(wrapper.emitted('add-env-row')).toHaveLength(1)

    await wrapper.get('button[aria-label="Remove variable FOO"]').trigger('click')
    expect(wrapper.emitted('remove-env-row')).toEqual([[0]])
  })

  it('hides the value input for an unset environment row', async () => {
    const wrapper = mountSettings({
      envRows: [{ row: { key: 'LEGACY_FLAG', value: '', mode: 'unset' }, originalIndex: 0 }],
    })
    await flushPromises()

    expect(wrapper.get('.runtime-env-row').classes()).toContain('runtime-env-row--unset')
    expect(wrapper.find('input[placeholder="value"]').exists()).toBe(false)
  })

  it('forwards custom argument edits and parse requests', async () => {
    const wrapper = mountSettings({ customArgs: '--foo bar' })
    await flushPromises()

    await wrapper.get('textarea').setValue('--baz qux')
    expect(wrapper.emitted('update:customArgs')?.at(-1)).toEqual(['--baz qux'])

    const parseIntoParameters = wrapper
      .findAll('button')
      .find((button) => button.text() === 'Parse into parameters')
    await parseIntoParameters.trigger('click')
    expect(wrapper.emitted('parse-command')).toEqual([['--foo bar']])
  })

  it('applies a companion selection through the model store', async () => {
    const wrapper = mountSettings()
    await flushPromises()

    await wrapper.get('#config-mmproj').setValue('mmproj-F16.gguf')
    const applyProjector = wrapper
      .findAll('button')
      .find((button) => button.attributes('data-label') === 'Apply')
    await applyProjector.trigger('click')
    await flushPromises()

    expect(updateModelProjector).toHaveBeenCalledWith('model-1', 'mmproj-F16.gguf', 7)
    expect(fetchModels).toHaveBeenCalled()
    expect(wrapper.emitted('refresh-model')).toHaveLength(1)
  })
})
