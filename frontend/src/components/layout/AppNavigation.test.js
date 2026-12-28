import { describe, it, expect, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { reactive, nextTick } from 'vue'

const route = reactive({ name: 'search' })

vi.mock('vue-router', () => ({
  useRoute: () => route,
}))

import AppNavigation from './AppNavigation.vue'

const RouterLinkStub = {
  props: ['to'],
  template: '<a :href="to" v-bind="$attrs"><slot /></a>',
}

describe('AppNavigation', () => {
  it('renders core nav items and updates the active route state', async () => {
    const wrapper = mount(AppNavigation, {
      global: {
        stubs: {
          RouterLink: RouterLinkStub,
        },
      },
    })

    const links = wrapper.findAll('a')
    expect(links).toHaveLength(7)
    expect(wrapper.text()).toContain('Models')
    expect(wrapper.text()).not.toContain('Restore')
    expect(wrapper.text()).toContain('Audio')
    expect(wrapper.text()).toContain('Media')
    expect(wrapper.text()).toContain('Search')
    expect(links[3].attributes('aria-label')).toBe('Search models')
    expect(wrapper.text()).toContain('Proxy')
    expect(wrapper.text()).toContain('Engines')
    expect(wrapper.text()).toContain('System')
    expect(links[3].attributes('aria-current')).toBe('page')
    expect(links[0].classes()).toContain('p-button-outlined')

    route.name = 'model-config'
    await nextTick()
    expect(wrapper.findAll('a')[0].attributes('aria-current')).toBe('page')

    route.name = 'media'
    await nextTick()
    expect(wrapper.findAll('a')[2].attributes('aria-current')).toBe('page')
    expect(wrapper.findAll('a')[2].attributes('href')).toBe('/media')

    route.name = 'engines'
    await nextTick()

    const updatedLinks = wrapper.findAll('a')
    expect(updatedLinks[5].attributes('aria-current')).toBe('page')
    expect(updatedLinks[5].classes()).not.toContain('p-button-outlined')
    route.name = 'system'
    await nextTick()
    expect(wrapper.findAll('a')[6].attributes('aria-current')).toBe('page')
    wrapper.unmount()
  })
})
