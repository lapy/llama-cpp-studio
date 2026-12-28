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
    expect(links).toHaveLength(6)
    expect(links.map((link) => link.attributes('href'))).toEqual([
      '/models',
      '/media',
      '/search',
      '/proxy',
      '/engines',
      '/system',
    ])
    expect(wrapper.text()).toContain('Models')
    expect(wrapper.text()).not.toContain('Restore')
    expect(wrapper.text()).not.toContain('Audio')
    expect(wrapper.text()).toContain('Media')
    expect(wrapper.text()).toContain('Search')
    expect(links[2].attributes('aria-label')).toBe('Search models')
    expect(wrapper.text()).toContain('Proxy')
    expect(wrapper.text()).toContain('Engines')
    expect(wrapper.text()).toContain('System')
    expect(links[2].attributes('aria-current')).toBe('page')
    expect(links[0].classes()).toContain('p-button-outlined')

    // The Operations group starts at Proxy (index 3): Models, Media, Search are
    // Workspace destinations; Proxy, Engines, System are Operations.
    const navChildren = [...wrapper.get('.nav-content').element.children]
    expect(navChildren.filter((node) => node.classList.contains('nav-section-label'))).toHaveLength(
      2,
    )
    const operationsStart = navChildren.findIndex(
      (node) => node.textContent?.trim() === 'Operations',
    )
    expect(operationsStart).toBeGreaterThan(0)
    expect(navChildren[operationsStart + 1].textContent).toContain('Proxy')

    route.name = 'model-config'
    await nextTick()
    expect(wrapper.findAll('a')[0].attributes('aria-current')).toBe('page')

    route.name = 'media'
    await nextTick()
    expect(wrapper.findAll('a')[1].attributes('aria-current')).toBe('page')
    expect(wrapper.findAll('a')[1].attributes('href')).toBe('/media')

    // Legacy /audio links redirect into the Media hub's audio view; the Media
    // destination remains the active entry even if resolved by its old name.
    route.name = 'audio'
    await nextTick()
    expect(wrapper.findAll('a')[1].attributes('aria-current')).toBe('page')

    route.name = 'engines'
    await nextTick()

    const updatedLinks = wrapper.findAll('a')
    expect(updatedLinks[4].attributes('aria-current')).toBe('page')
    expect(updatedLinks[4].classes()).not.toContain('p-button-outlined')
    route.name = 'system'
    await nextTick()
    expect(wrapper.findAll('a')[5].attributes('aria-current')).toBe('page')
    wrapper.unmount()
  })
})
