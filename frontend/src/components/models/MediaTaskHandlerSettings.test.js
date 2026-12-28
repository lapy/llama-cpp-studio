import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import { computed } from 'vue'

import MediaTaskHandlerSettings from './MediaTaskHandlerSettings.vue'

const SERVING_ENGINE = 'fixture_serving_engine'
const HANDLER_ALPHA = 'fixture_task_runner_alpha'
const HANDLER_BETA = 'fixture_task_runner_beta'
const HANDLER_DORMANT = 'fixture_task_runner_dormant'
const REMOVED_HANDLER = 'fixture_removed_handler'
const KIND_ALPHA = 'kind_alpha'
const KIND_BETA = 'kind_beta'

const NONE_LABEL = 'None — forward image & video endpoints to the serving engine'
const NONE_HINT =
  'Image and video generation requests forward to the serving engine; use the handler only if you want Studio to run one-shot media jobs.'

function fixtureDescriptors() {
  return [
    {
      id: SERVING_ENGINE,
      label: 'Fixture serving engine',
      runnable: true,
      enabled: true,
      artifact_formats: ['gguf'],
    },
    {
      id: HANDLER_ALPHA,
      label: 'Fixture task runner',
      runnable: true,
      enabled: true,
      media_task_handler: true,
      media_task_kinds: [
        {
          id: KIND_ALPHA,
          label: 'Still frames',
          endpoint: '/v1/images/generations',
          presets: [
            { id: 'preset_crisp', label: 'Crisp preset' },
            { id: 'preset_soft', label: 'Soft preset' },
          ],
          gpu_profiles: [
            { id: 'profile_small', label: 'Small profile' },
            { id: 'profile_wide', label: 'Wide profile' },
          ],
        },
        {
          id: KIND_BETA,
          label: 'Moving frames',
          endpoint: '/v1/videos/generations',
          presets: [{ id: 'preset_motion', label: 'Motion preset' }],
          gpu_profiles: [{ id: 'profile_pair', label: 'Paired profile' }],
        },
      ],
    },
    {
      id: HANDLER_BETA,
      label: 'Second task runner',
      runnable: true,
      enabled: true,
      media_task_handler: true,
      media_task_kinds: [
        {
          id: KIND_BETA,
          label: 'Moving frames',
          endpoint: '/v1/videos/generations',
          presets: [{ id: 'preset_short', label: 'Short preset' }],
          gpu_profiles: [{ id: 'profile_single', label: 'Single profile' }],
        },
      ],
    },
    {
      id: HANDLER_DORMANT,
      label: 'Dormant task runner',
      runnable: false,
      enabled: true,
      media_task_handler: true,
      media_task_kinds: [
        {
          id: KIND_ALPHA,
          label: 'Still frames',
          endpoint: '/v1/images/generations',
          presets: [{ id: 'preset_dormant', label: 'Dormant preset' }],
          gpu_profiles: [{ id: 'profile_dormant', label: 'Dormant profile' }],
        },
      ],
    },
  ]
}

const selectStub = {
  props: [
    'modelValue',
    'options',
    'optionLabel',
    'optionValue',
    'optionDisabled',
    'inputId',
    'labelId',
    'ariaLabel',
    'pt',
    'disabled',
  ],
  emits: ['update:modelValue'],
  setup(props) {
    return {
      describedBy: computed(() => props.pt?.label?.['aria-describedby'] || ''),
    }
  },
  template: `
    <select
      :id="inputId || labelId"
      :aria-label="ariaLabel"
      :aria-describedby="describedBy"
      :disabled="disabled"
      :value="modelValue ?? ''"
      @change="$emit('update:modelValue', $event.target.value)"
    >
      <option
        v-for="option in options || []"
        :key="option.value"
        :value="option.value"
        :disabled="Boolean(optionDisabled ? option[optionDisabled] : option.disabled)"
      >{{ optionLabel ? option[optionLabel] : option.label }}</option>
    </select>
  `,
}

function mountSettings(props = {}) {
  return mount(MediaTaskHandlerSettings, {
    props: { descriptors: fixtureDescriptors(), ...props },
    global: { stubs: { Select: selectStub } },
  })
}

function normalizedText(wrapper) {
  return wrapper.text().replace(/\s+/g, ' ').trim()
}

function optionValues(wrapper, id) {
  return wrapper
    .get(`#${id}`)
    .findAll('option')
    .map((option) => option.attributes('value'))
}

function optionByValue(wrapper, id, value) {
  return wrapper
    .get(`#${id}`)
    .findAll('option')
    .find((option) => option.attributes('value') === value)
}

describe('MediaTaskHandlerSettings', () => {
  it('shows the None option and only handler-capable descriptors with accessible names', () => {
    const wrapper = mountSettings()

    expect(wrapper.get('label[for="media-task-handler"]').text()).toBe('Media task handler')
    const select = wrapper.get('#media-task-handler')
    expect(select.attributes('aria-label')).toBe('Media task handler')
    expect(select.attributes('aria-describedby')).toBe('media-task-handler-hint')
    expect(select.element.value).toBe('')

    expect(optionValues(wrapper, 'media-task-handler')).toEqual([
      '',
      HANDLER_ALPHA,
      HANDLER_BETA,
      HANDLER_DORMANT,
    ])
    expect(optionByValue(wrapper, 'media-task-handler', '').text()).toBe(NONE_LABEL)
    expect(optionByValue(wrapper, 'media-task-handler', HANDLER_ALPHA).text()).toBe(
      'Fixture task runner — one-shot task handler',
    )
    const dormant = optionByValue(wrapper, 'media-task-handler', HANDLER_DORMANT)
    expect(dormant.text()).toContain('one-shot task handler')
    expect(dormant.text()).toContain('needs active install')
    expect(dormant.attributes('disabled')).toBeDefined()
    expect(
      wrapper
        .get('#media-task-handler')
        .findAll('option')
        .some((option) => option.attributes('value') === SERVING_ENGINE),
    ).toBe(false)

    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toBe(NONE_HINT)
    expect(wrapper.findAll('fieldset')).toHaveLength(0)
  })

  it('renders per-kind preset and GPU profile selects with the selected handler hint', () => {
    const wrapper = mountSettings({
      handler: HANDLER_ALPHA,
      presets: { [KIND_ALPHA]: 'preset_crisp', [KIND_BETA]: 'preset_motion' },
      gpuProfiles: { [KIND_ALPHA]: 'profile_wide' },
    })

    expect(wrapper.get('#media-task-handler').element.value).toBe(HANDLER_ALPHA)
    const fieldsets = wrapper.findAll('fieldset')
    expect(fieldsets).toHaveLength(2)
    expect(fieldsets.map((fieldset) => fieldset.get('legend').text())).toEqual([
      'Still frames',
      'Moving frames',
    ])

    for (const [suffix, name] of [
      ['preset', 'Still frames preset'],
      ['gpu-profile', 'Still frames GPU profile'],
    ]) {
      const id = `media-task-${suffix}-${KIND_ALPHA}`
      expect(wrapper.get(`label[for="${id}"]`).text()).toBe(name)
      const select = wrapper.get(`#${id}`)
      expect(select.attributes('aria-label')).toBe(name)
      expect(select.attributes('aria-describedby')).toBe(`media-task-kind-hint-${KIND_ALPHA}`)
    }
    expect(wrapper.get(`#media-task-preset-${KIND_BETA}`).attributes('aria-label')).toBe(
      'Moving frames preset',
    )
    expect(wrapper.get(`#media-task-gpu-profile-${KIND_BETA}`).attributes('aria-label')).toBe(
      'Moving frames GPU profile',
    )

    expect(optionValues(wrapper, `media-task-preset-${KIND_ALPHA}`)).toEqual([
      '',
      'preset_crisp',
      'preset_soft',
    ])
    expect(optionByValue(wrapper, `media-task-preset-${KIND_ALPHA}`, '').text()).toBe(
      'Default (first preset)',
    )
    expect(optionByValue(wrapper, `media-task-preset-${KIND_ALPHA}`, 'preset_soft').text()).toBe(
      'Soft preset',
    )
    expect(optionValues(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`)).toEqual([
      '',
      'profile_small',
      'profile_wide',
    ])
    expect(optionByValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`, '').text()).toBe(
      'Default (first profile)',
    )
    expect(
      optionByValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`, 'profile_wide').text(),
    ).toBe('Wide profile')

    expect(wrapper.get(`#media-task-preset-${KIND_ALPHA}`).element.value).toBe('preset_crisp')
    expect(wrapper.get(`#media-task-preset-${KIND_BETA}`).element.value).toBe('preset_motion')
    expect(wrapper.get(`#media-task-gpu-profile-${KIND_ALPHA}`).element.value).toBe('profile_wide')
    expect(wrapper.get(`#media-task-gpu-profile-${KIND_BETA}`).element.value).toBe('')

    const hint = normalizedText(wrapper.get('#media-task-handler-hint'))
    expect(hint).toContain(
      '/v1/images/generations and /v1/videos/generations run one-shot media jobs on Fixture task runner',
    )
    expect(hint).toContain('evict overlapping LLM servers')
    expect(hint).toContain('return after the artifact is ready')
    expect(hint).toContain('The serving engine is not used for those requests.')
  })

  it('emits preset and GPU profile selections while preserving the other choices', async () => {
    const wrapper = mountSettings({
      handler: HANDLER_ALPHA,
      presets: { [KIND_ALPHA]: 'preset_crisp' },
      gpuProfiles: { [KIND_BETA]: 'profile_pair' },
    })

    await wrapper.get(`#media-task-preset-${KIND_BETA}`).setValue('preset_motion')
    let changes = wrapper.emitted('change')
    expect(changes.at(-1)[0]).toEqual({
      handler: HANDLER_ALPHA,
      presets: { [KIND_ALPHA]: 'preset_crisp', [KIND_BETA]: 'preset_motion' },
      gpuProfiles: { [KIND_BETA]: 'profile_pair' },
    })

    let next = changes.at(-1)[0]
    await wrapper.setProps({
      handler: next.handler,
      presets: next.presets,
      gpuProfiles: next.gpuProfiles,
    })
    await wrapper.get(`#media-task-gpu-profile-${KIND_ALPHA}`).setValue('profile_small')
    changes = wrapper.emitted('change')
    expect(changes.at(-1)[0]).toEqual({
      handler: HANDLER_ALPHA,
      presets: { [KIND_ALPHA]: 'preset_crisp', [KIND_BETA]: 'preset_motion' },
      gpuProfiles: { [KIND_BETA]: 'profile_pair', [KIND_ALPHA]: 'profile_small' },
    })

    next = changes.at(-1)[0]
    await wrapper.setProps({
      handler: next.handler,
      presets: next.presets,
      gpuProfiles: next.gpuProfiles,
    })
    await wrapper.get(`#media-task-preset-${KIND_BETA}`).setValue('')
    changes = wrapper.emitted('change')
    expect(changes.at(-1)[0].presets).toEqual({ [KIND_ALPHA]: 'preset_crisp' })
    expect(changes.at(-1)[0].presets).not.toHaveProperty(KIND_BETA)

    next = changes.at(-1)[0]
    await wrapper.setProps({
      handler: next.handler,
      presets: next.presets,
      gpuProfiles: next.gpuProfiles,
    })
    await wrapper.get(`#media-task-gpu-profile-${KIND_ALPHA}`).setValue('')
    changes = wrapper.emitted('change')
    expect(changes.at(-1)[0].gpuProfiles).toEqual({ [KIND_BETA]: 'profile_pair' })
    expect(changes.at(-1)[0].gpuProfiles).not.toHaveProperty(KIND_ALPHA)
  })

  it('clears both override maps when the handler changes or is cleared', async () => {
    const wrapper = mountSettings({
      handler: HANDLER_ALPHA,
      presets: { [KIND_ALPHA]: 'preset_crisp', [KIND_BETA]: 'preset_motion' },
      gpuProfiles: { [KIND_ALPHA]: 'profile_small' },
    })

    await wrapper.get('#media-task-handler').setValue(HANDLER_BETA)
    let change = wrapper.emitted('change').at(-1)[0]
    expect(change).toEqual({ handler: HANDLER_BETA, presets: {}, gpuProfiles: {} })

    await wrapper.setProps({
      handler: change.handler,
      presets: change.presets,
      gpuProfiles: change.gpuProfiles,
    })
    expect(wrapper.findAll('fieldset')).toHaveLength(1)
    expect(wrapper.get('legend').text()).toBe('Moving frames')
    expect(wrapper.get(`#media-task-preset-${KIND_BETA}`).element.value).toBe('')
    expect(wrapper.get(`#media-task-gpu-profile-${KIND_BETA}`).element.value).toBe('')
    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toContain(
      '/v1/videos/generations run one-shot media jobs on Second task runner',
    )

    await wrapper.get('#media-task-handler').setValue('')
    change = wrapper.emitted('change').at(-1)[0]
    expect(change).toEqual({ handler: '', presets: {}, gpuProfiles: {} })

    await wrapper.setProps({ handler: '', presets: {}, gpuProfiles: {} })
    expect(wrapper.findAll('fieldset')).toHaveLength(0)
    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toBe(NONE_HINT)
  })

  it('keeps a saved handler visible when unavailable and lets None clear it', async () => {
    const wrapper = mountSettings({
      handler: HANDLER_DORMANT,
      presets: { [KIND_ALPHA]: 'preset_dormant' },
      gpuProfiles: { [KIND_ALPHA]: 'profile_dormant' },
    })

    const select = wrapper.get('#media-task-handler')
    expect(select.element.value).toBe(HANDLER_DORMANT)
    const dormant = optionByValue(wrapper, 'media-task-handler', HANDLER_DORMANT)
    expect(dormant.attributes('disabled')).toBeDefined()
    expect(dormant.text()).toContain('Dormant task runner — one-shot task handler')
    expect(dormant.text()).toContain('saved, needs active install')
    expect(optionByValue(wrapper, 'media-task-handler', '').attributes('disabled')).toBeUndefined()

    const hint = wrapper.get('#media-task-handler-hint')
    expect(hint.classes()).toContain('media-task-handler__hint--warning')
    const text = normalizedText(hint)
    expect(text).toContain(
      'Dormant task runner is saved for this model, but it is unavailable. It needs an active install.',
    )
    expect(text).toContain('Choose None to forward image and video requests to the serving engine')

    // Saved overrides stay visible for the selected handler instead of being blanked.
    expect(wrapper.get(`#media-task-preset-${KIND_ALPHA}`).element.value).toBe('preset_dormant')
    expect(wrapper.get(`#media-task-gpu-profile-${KIND_ALPHA}`).element.value).toBe(
      'profile_dormant',
    )

    await wrapper.get('#media-task-handler').setValue('')
    expect(wrapper.emitted('change').at(-1)[0]).toEqual({
      handler: '',
      presets: {},
      gpuProfiles: {},
    })
  })

  it('keeps a saved handler that no descriptor offers visible and clearable', async () => {
    const wrapper = mountSettings({ handler: REMOVED_HANDLER })

    expect(wrapper.get('#media-task-handler').element.value).toBe(REMOVED_HANDLER)
    const option = optionByValue(wrapper, 'media-task-handler', REMOVED_HANDLER)
    expect(option).toBeDefined()
    expect(option.attributes('disabled')).toBeDefined()
    expect(option.text()).toBe(`${REMOVED_HANDLER} — one-shot task handler (saved, unavailable)`)
    const text = normalizedText(wrapper.get('#media-task-handler-hint'))
    expect(text).toContain('is saved for this model, but it is unavailable.')
    expect(text).toContain(
      'No installed engine descriptor currently offers this one-shot task handler.',
    )
    expect(optionByValue(wrapper, 'media-task-handler', '').attributes('disabled')).toBeUndefined()

    await wrapper.get('#media-task-handler').setValue('')
    expect(wrapper.emitted('change').at(-1)[0]).toEqual({
      handler: '',
      presets: {},
      gpuProfiles: {},
    })
  })

  it('keeps saved preset and GPU profile ids visible when the descriptor no longer lists them', () => {
    const wrapper = mountSettings({
      handler: HANDLER_ALPHA,
      presets: { [KIND_ALPHA]: 'legacy_preset' },
      gpuProfiles: { [KIND_ALPHA]: 'legacy_profile' },
    })

    const preset = wrapper.get(`#media-task-preset-${KIND_ALPHA}`)
    expect(preset.element.value).toBe('legacy_preset')
    expect(optionByValue(wrapper, `media-task-preset-${KIND_ALPHA}`, 'legacy_preset').text()).toBe(
      'legacy_preset (saved, not offered)',
    )
    expect(optionByValue(wrapper, `media-task-preset-${KIND_ALPHA}`, '').text()).toBe(
      'Default (first preset)',
    )

    const profile = wrapper.get(`#media-task-gpu-profile-${KIND_ALPHA}`)
    expect(profile.element.value).toBe('legacy_profile')
    expect(
      optionByValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`, 'legacy_profile').text(),
    ).toBe('legacy_profile (saved, not offered)')
    expect(optionByValue(wrapper, `media-task-gpu-profile-${KIND_ALPHA}`, '').text()).toBe(
      'Default (first profile)',
    )
  })

  it('summarises multiple endpoints and falls back to generic endpoint copy', () => {
    const multi = fixtureDescriptors()
    multi[1].media_task_kinds[0].endpoint = '/v1/fixture-a'
    multi[1].media_task_kinds[1].endpoint = '/v1/fixture-b'
    const wrapper = mountSettings({ descriptors: multi, handler: HANDLER_ALPHA })
    expect(normalizedText(wrapper.get('#media-task-handler-hint'))).toContain(
      '/v1/fixture-a and /v1/fixture-b run one-shot media jobs on Fixture task runner',
    )

    const bare = fixtureDescriptors()
    for (const kind of bare[1].media_task_kinds) delete kind.endpoint
    const bareWrapper = mountSettings({ descriptors: bare, handler: HANDLER_ALPHA })
    expect(normalizedText(bareWrapper.get('#media-task-handler-hint'))).toContain(
      'Image and video generation requests run one-shot media jobs on Fixture task runner',
    )
  })
})
