import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import MediaJobCard from './MediaJobCard.vue'

const VideoPreset = {
  id: 'preset-video',
  label: 'Video Preset',
  kind: 'video',
  params: [],
  output: { artifact: 'output.mp4', mime_type: 'video/mp4', media_kind: 'video' },
}
const ImagePreset = {
  id: 'preset-image',
  label: 'Image Preset',
  kind: 'image',
  params: [],
  output: { artifact: 'output.png', mime_type: 'image/png', media_kind: 'image' },
}

function jobFor(kind, overrides = {}) {
  const preset = kind === 'image' ? ImagePreset : VideoPreset
  return {
    id: `job-${kind}-1`,
    kind,
    status: 'completed',
    preset_id: preset.id,
    artifact_url: `/api/media/artifacts/job-${kind}-1`,
    artifact_path: `jobs/job-${kind}-1/${preset.output.artifact}`,
    params: { prompt: 'A small test scene' },
    params_json: '{"prompt":"A small test scene"}',
    media_meta: kind === 'image' ? { width: 1024, height: 1024 } : { duration: 4.5 },
    progress: { stage: 'completed', step: null, total_steps: null, elapsed_s: 5, message: null },
    created_at: '2026-01-01T12:00:00.000Z',
    started_at: '2026-01-01T12:00:00.000Z',
    finished_at: '2026-01-01T12:00:05.000Z',
    gpu_profile: 'gpu-quad',
    gpu_profile_label: '4× Test GPU TP4',
    ...overrides,
  }
}

function mountCard(job, preset, props = {}) {
  return mount(MediaJobCard, {
    props: { job, preset, logs: ['run log line'], isActive: false, ...props },
    global: {
      stubs: {
        Button: {
          props: ['label', 'loading', 'disabled'],
          template: '<button type="button">{{ label }}</button>',
        },
        Tag: {
          props: ['value', 'severity'],
          template: '<span class="tag-stub">{{ value }}</span>',
        },
        StateBanner: { template: '<div class="banner-stub"><slot /></div>' },
        LogOutput: {
          props: ['lines'],
          template: '<div data-testid="log-output-stub">{{ lines.join("\\n") }}</div>',
        },
      },
    },
  })
}

describe('MediaJobCard inline result', () => {
  it('shows a completed image result below the run log with a download link', () => {
    const wrapper = mountCard(jobFor('image'), ImagePreset)
    const result = wrapper.get('[data-testid="run-result"]')
    const image = result.get('[data-testid="run-result-image"]')

    expect(image.element.tagName).toBe('IMG')
    expect(image.attributes('src')).toBe('/api/media/artifacts/job-image-1')
    expect(image.attributes('alt')).toContain('Image Preset result')
    expect(result.get('[data-testid="run-result-download"]').attributes('href')).toBe(
      '/api/media/artifacts/job-image-1',
    )
    expect(result.get('[data-testid="run-result-download"]').attributes('download')).toBe(
      'output.png',
    )
    expect(result.element.previousElementSibling?.dataset.testid).toBe('run-logs')
    expect(wrapper.get('[data-testid="run-logs"]').attributes('open')).toBeUndefined()
    expect(wrapper.find('[data-testid="run-result-video"]').exists()).toBe(false)
  })

  it('shows a completed video result inline with native controls', () => {
    const wrapper = mountCard(jobFor('video'), VideoPreset)
    const result = wrapper.get('[data-testid="run-result"]')
    const video = result.get('[data-testid="run-result-video"]')

    expect(video.element.tagName).toBe('VIDEO')
    expect(video.attributes('src')).toBe('/api/media/artifacts/job-video-1')
    expect(video.attributes('controls')).toBeDefined()
    expect(video.attributes('playsinline')).toBeDefined()
    expect(result.get('[data-testid="run-result-download"]').attributes('download')).toBe(
      'output.mp4',
    )
    expect(result.element.previousElementSibling?.dataset.testid).toBe('run-logs')
    expect(wrapper.find('[data-testid="run-result-image"]').exists()).toBe(false)
  })

  it('does not show a result while the run is active or failed', () => {
    const active = mountCard(
      jobFor('video', { status: 'running', finished_at: null }),
      VideoPreset,
      { isActive: true },
    )
    expect(active.find('[data-testid="run-result"]').exists()).toBe(false)

    const failed = mountCard(
      jobFor('image', { status: 'failed', error: 'render failed' }),
      ImagePreset,
    )
    expect(failed.find('[data-testid="run-result"]').exists()).toBe(false)
    expect(failed.get('[data-testid="run-error"]').text()).toContain('render failed')
  })
})
