import { mount, flushPromises } from '@vue/test-utils'
import { describe, it, expect, vi } from 'vitest'
const push = vi.fn()
vi.mock('vue-router', () => ({ useRouter: () => ({ push }) }))
import WorkspaceNavigator from './WorkspaceNavigator.vue'
function mountNavigator() {
  return mount(WorkspaceNavigator, {
    global: {
      stubs: {
        Dialog: {
          props: ['visible'],
          emits: ['update:visible'],
          template: '<div v-if="visible" role="dialog"><slot /></div>',
        },
      },
    },
  })
}
describe('WorkspaceNavigator', () => {
  it('opens with the workspace shortcut, searches tools, and navigates with Enter', async () => {
    const wrapper = mountNavigator()
    window.dispatchEvent(
      new window.KeyboardEvent('keydown', { key: 'k', ctrlKey: true, cancelable: true }),
    )
    await flushPromises()
    const input = wrapper.get('input')
    await input.setValue('backup')
    expect(wrapper.findAll('[role="option"]')).toHaveLength(1)
    expect(wrapper.text()).toContain('Backup & restore')
    await input.trigger('keydown', { key: 'Enter' })
    expect(push).toHaveBeenCalledWith('/system#config-backup')
    expect(wrapper.find('[role="dialog"]').exists()).toBe(false)
    wrapper.unmount()
  })
  it('matches independent terms across destination descriptions and labels', async () => {
    const wrapper = mountNavigator()
    await wrapper.get('.workspace-search').trigger('click')
    await wrapper.get('input').setValue('export restore')
    expect(wrapper.text()).toContain('Backup & restore')
    expect(wrapper.findAll('[role="option"]')).toHaveLength(1)
    wrapper.unmount()
  })
  it('offers Media as a workspace destination', async () => {
    push.mockClear()
    const wrapper = mountNavigator()
    await wrapper.get('.workspace-search').trigger('click')
    await wrapper.get('input').setValue('media')
    expect(wrapper.findAll('[role="option"]')).toHaveLength(1)
    expect(wrapper.text()).toContain('Media')
    await wrapper.get('input').trigger('keydown', { key: 'Enter' })
    expect(push).toHaveBeenCalledWith('/media')
    wrapper.unmount()
    window.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'k', ctrlKey: true }))
  })
  it('finds audio and visual work under the single Media destination', async () => {
    for (const term of ['audio', 'speech', 'tts', 'asr', 'music', 'gallery', 'video']) {
      const wrapper = mountNavigator()
      await wrapper.get('.workspace-search').trigger('click')
      await wrapper.get('input').setValue(term)
      const options = wrapper.findAll('[role="option"]')
      expect(options, `search term ${term}`).toHaveLength(1)
      expect(options[0].text()).toContain('Media')
      wrapper.unmount()
    }
    window.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'k', ctrlKey: true }))
  })
  it('supports arrow keys and handles an empty search without navigating', async () => {
    push.mockClear()
    const wrapper = mountNavigator()
    await wrapper.get('.workspace-search').trigger('click')
    const input = wrapper.get('input')
    await input.trigger('keydown', { key: 'ArrowDown' })
    expect(wrapper.findAll('[role="option"]')[1].attributes('aria-selected')).toBe('true')
    await input.setValue('nothing matches this')
    await input.trigger('keydown', { key: 'ArrowDown' })
    await input.trigger('keydown', { key: 'Enter' })
    expect(push).not.toHaveBeenCalled()
    expect(wrapper.text()).toContain('No destinations match')
    wrapper.unmount()
    window.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'k', ctrlKey: true }))
  })
})
