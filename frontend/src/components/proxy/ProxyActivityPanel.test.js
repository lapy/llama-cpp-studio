import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import ProxyActivityPanel from './ProxyActivityPanel.vue'

function mountPanel(activity) {
  return mount(ProxyActivityPanel, {
    props: { activity },
    global: {
      stubs: {
        PageSection: { template: '<section><slot name="meta" /><slot /></section>' },
        Tag: { props: ['value'], template: '<span class="tag">{{ value }}</span>' },
        EmptyState: { template: '<div class="empty" />' },
      },
    },
  })
}

describe('ProxyActivityPanel', () => {
  it('shows the failure reason for failed engine events', () => {
    const wrapper = mountPanel([
      {
        type: 'failed',
        model: 'demo',
        pid: 42,
        failure_reason: 'engine exited with status 1',
        timestamp: 1700000000,
      },
    ])
    expect(wrapper.text()).toContain('engine exited with status 1')
  })

  it('keeps only the latest loading-progress event per model', () => {
    const wrapper = mountPanel([
      { type: 'loading_progress', model: 'demo', loading_progress: 50, timestamp: 1 },
      { type: 'loading_progress', model: 'demo', loading_progress: 75, timestamp: 2 },
      { type: 'failed', model: 'demo', failure_reason: 'exited', timestamp: 3 },
    ])
    expect(wrapper.text()).toContain('75% loaded')
    expect(wrapper.text()).not.toContain('50% loaded')
    expect(wrapper.text()).toContain('2 events')
  })
})
