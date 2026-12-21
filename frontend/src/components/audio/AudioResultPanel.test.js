import { afterEach, describe, expect, it } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'

import AudioResultPanel from './AudioResultPanel.vue'

enableAutoUnmount(afterEach)

// No emits:['click'] so parent @click falls through as a native listener.
const buttonStub = {
  props: ['label', 'icon', 'size', 'severity', 'outlined'],
  template: '<button type="button" :data-label="label">{{ label }}</button>',
}

function mountPanel(props = {}) {
  return mount(AudioResultPanel, {
    props,
    global: {
      stubs: {
        Button: buttonStub,
        Message: {
          props: ['severity', 'closable'],
          template: '<div class="message"><slot /></div>',
        },
      },
    },
  })
}

describe('AudioResultPanel', () => {
  it('renders nothing when empty', () => {
    const wrapper = mountPanel()
    expect(wrapper.find('.page-section').exists()).toBe(false)
    expect(wrapper.get('.audio-result-region').attributes('role')).toBe('status')
  })

  it('shows the provided placeholder before any result exists', () => {
    const wrapper = mountPanel({ placeholder: 'Generated audio will appear here.' })
    expect(wrapper.get('.audio-result-placeholder').text()).toContain(
      'Generated audio will appear here.',
    )
  })

  it('shows an inline loading state while generating without prior content', () => {
    const wrapper = mountPanel({ loading: true })
    expect(wrapper.get('.audio-result-pending').text()).toContain('Generating task output')
    expect(wrapper.get('.audio-result-region').attributes('aria-busy')).toBe('true')
  })

  it('exposes a polite live region and busy state for results', async () => {
    const wrapper = mountPanel({ loading: true })
    const region = wrapper.get('.audio-result-region')
    expect(region.attributes('role')).toBe('status')
    expect(region.attributes('aria-live')).toBe('polite')
    expect(region.attributes('aria-busy')).toBe('true')

    await wrapper.setProps({
      loading: false,
      clips: [
        {
          id: 'audio',
          label: 'Audio',
          url: 'blob:a',
          blob: new Blob([new Uint8Array([1])], { type: 'audio/wav' }),
          filename: 'audio.wav',
        },
      ],
    })
    expect(region.attributes('aria-busy')).toBe('false')
    expect(wrapper.find('audio.audio-player').exists()).toBe(true)
  })

  it('renders player and download for each audio clip', async () => {
    const clips = [
      {
        id: 'audio',
        label: 'Audio',
        url: 'blob:primary',
        blob: new Blob([new Uint8Array([1])], { type: 'audio/wav' }),
        filename: 'music.wav',
      },
      {
        id: 'drums',
        label: 'drums',
        url: 'blob:drums',
        blob: new Blob([new Uint8Array([2])], { type: 'audio/wav' }),
        filename: 'drums.wav',
      },
    ]
    const wrapper = mountPanel({ clips })

    const players = wrapper.findAll('audio.audio-player')
    expect(players).toHaveLength(2)
    expect(players[0].attributes('src')).toBe('blob:primary')
    expect(players[1].attributes('src')).toBe('blob:drums')
    expect(wrapper.text()).toContain('drums')
    expect(wrapper.find('button[data-label="Download Audio"]').exists()).toBe(true)
    expect(wrapper.find('button[data-label="Download drums"]').exists()).toBe(true)

    await wrapper.find('button[data-label="Download Audio"]').trigger('click')
    await flushPromises()
    expect(wrapper.emitted('download')?.[0]?.[0]).toMatchObject({
      id: 'audio',
      filename: 'music.wav',
    })
  })

  it('shows error and metadata text alongside clips', () => {
    const wrapper = mountPanel({
      error: 'boom',
      text: '{"timing":{"wall_ms":12}}',
      clips: [
        {
          id: 'audio',
          label: 'Audio',
          url: 'blob:a',
          blob: new Blob([new Uint8Array([1])], { type: 'audio/wav' }),
          filename: 'audio.wav',
        },
      ],
    })

    expect(wrapper.text()).toContain('boom')
    expect(wrapper.text()).toContain('"wall_ms":12')
    expect(wrapper.find('audio').exists()).toBe(true)
  })

  it('preserves transcript whitespace exactly without template whitespace', () => {
    const transcript = '\n  first line\n    indented  \n\nlast line  '
    const wrapper = mountPanel({ text: transcript })
    const transcriptNode = wrapper.get('.audio-transcript')

    expect(transcriptNode.element.textContent).toBe(transcript)
    expect(transcriptNode.attributes('aria-label')).toBe('Audio text result')
    expect(transcriptNode.attributes('tabindex')).toBe('0')
  })

  it('uses Download WAV label for a single clip', () => {
    const wrapper = mountPanel({
      clips: [
        {
          id: 'audio',
          label: 'Audio',
          url: 'blob:a',
          blob: new Blob([new Uint8Array([1])], { type: 'audio/wav' }),
          filename: 'speech.wav',
        },
      ],
    })
    expect(wrapper.find('button[data-label="Download WAV"]').exists()).toBe(true)
  })
})
