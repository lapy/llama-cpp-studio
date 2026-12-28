import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import { createPinia, setActivePinia } from 'pinia'

const toastAdd = vi.fn()
const confirmRequire = vi.fn()

vi.mock('primevue/usetoast', () => ({
  useToast: () => ({ add: toastAdd }),
}))

vi.mock('primevue/useconfirm', () => ({
  useConfirm: () => ({ require: (...args) => confirmRequire(...args) }),
}))

vi.mock('@/api/media', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    fetchMediaPresets: vi.fn(),
    uploadMediaAsset: vi.fn(),
    createMediaJob: vi.fn(),
    fetchMediaJobs: vi.fn(),
    fetchMediaJob: vi.fn(),
    cancelMediaJob: vi.fn(),
    deleteMediaJob: vi.fn(),
    uploadAudioResult: vi.fn(),
    fetchAudioResults: vi.fn(),
    deleteAudioResult: vi.fn(),
  }
})

import * as mediaApi from '@/api/media'
import { ENGINE_DESCRIPTORS } from '@/engines/registry'
import MediaGalleryView from './MediaGalleryView.vue'

enableAutoUnmount(afterEach)

const { fetchMediaPresets, fetchMediaJobs, deleteMediaJob, fetchAudioResults, deleteAudioResult } =
  mediaApi

// ---------------------------------------------------------------------------
// Generic API fixtures: ids, labels, task names, and model names are payload
// data, deliberately unrelated to any installed engine.
// ---------------------------------------------------------------------------

const PRESETS = [
  {
    id: 'preset-video',
    label: 'Video Preset',
    description: 'Short test clips.',
    kind: 'video',
    kind_label: 'Video',
    engine_id: 'engine-a',
    engine_label: 'Engine A',
    subcommand: ['video'],
    defaults: {},
    params: [],
    allowed_gpu_profiles: ['gpu-quad'],
    max_reference_images: 0,
    prompt: { label: 'Prompt', required: true, max_length: 200 },
    output: { mode: 'file', artifact: 'output.mp4', mime_type: 'video/mp4', media_kind: 'video' },
    stages: [],
  },
  {
    id: 'preset-image',
    label: 'Image Preset',
    description: 'Still test images.',
    kind: 'image',
    kind_label: 'Image',
    engine_id: 'engine-b',
    engine_label: 'Engine B',
    subcommand: ['image'],
    defaults: {},
    params: [],
    allowed_gpu_profiles: ['gpu-image'],
    max_reference_images: 0,
    prompt: { label: 'Prompt', required: true, max_length: 200 },
    output: { mode: 'file', artifact: 'output.png', mime_type: 'image/png', media_kind: 'image' },
    stages: [],
  },
]

function visualJob(overrides = {}) {
  const id = overrides.id || 'job-video-0001'
  const kind = overrides.kind || 'video'
  const presetId = overrides.preset_id || (kind === 'image' ? 'preset-image' : 'preset-video')
  const params = overrides.params || { prompt: 'Ocean waves at dusk' }
  const base = {
    id,
    kind,
    status: 'completed',
    preset_id: presetId,
    engine_id: 'engine-a',
    gpu_profile: 'gpu-quad',
    gpu_profile_label: '4× Test GPU TP4',
    params,
    params_json: JSON.stringify(params),
    progress: { stage: '', step: null, total_steps: null, elapsed_s: 5, message: null },
    progress_json: null,
    pid: null,
    pgid: null,
    artifact_path: `jobs/${id}/output.${kind === 'image' ? 'png' : 'mp4'}`,
    artifact_url: `/api/media/artifacts/${id}`,
    media_meta: kind === 'image' ? { width: 1024, height: 768 } : { duration: 5.17 },
    media_meta_json: null,
    error: null,
    created_at: '2026-01-01T12:00:00.000Z',
    started_at: '2026-01-01T12:00:00.000Z',
    finished_at: '2026-01-01T12:00:05.170Z',
    events_url: `/api/media/jobs/${id}/events`,
  }
  return { ...base, ...overrides, params, params_json: JSON.stringify(params) }
}

function audioResult(overrides = {}) {
  const id = overrides.id || 'audio-0001'
  return {
    id,
    kind: 'audio',
    label: 'Narration take',
    filename: 'narration.wav',
    mime_type: 'audio/wav',
    size: 2048,
    duration_s: 2.5,
    model_id: 'model-a',
    model_label: 'Model A',
    task: 'tts',
    task_label: 'Speech',
    prompt: 'A calm narrator',
    input: { text: 'A calm narrator' },
    sample_rate: 24000,
    channels: 1,
    created_at: '2026-01-02T03:04:05.000Z',
    url: `/api/media/audio-results/${id}/audio`,
    ...overrides,
  }
}

const ButtonStub = {
  props: ['label', 'icon', 'loading', 'disabled', 'text', 'severity', 'outlined', 'size'],
  emits: ['click'],
  template:
    '<button type="button" :data-label="label" :disabled="disabled" @click="$emit(`click`)"><slot />{{ label }}</button>',
}

const TagStub = {
  props: ['value', 'severity'],
  template: '<span class="tag-stub">{{ value }}</span>',
}

const LoadingStateStub = {
  props: ['message', 'inline', 'small'],
  template: '<div class="loading-stub" role="status">{{ message }}</div>',
}

const mountStubs = { Button: ButtonStub, Tag: TagStub, LoadingState: LoadingStateStub }

function mountGallery() {
  return mount(MediaGalleryView, {
    attachTo: document.body,
    global: { stubs: mountStubs },
  })
}

async function mountReady() {
  const wrapper = mountGallery()
  await flushPromises()
  return wrapper
}

function toastSummaries() {
  return toastAdd.mock.calls.map(([entry]) => entry.summary)
}

let completedPage
let audioPage

beforeEach(() => {
  setActivePinia(createPinia())
  toastAdd.mockReset()
  confirmRequire.mockReset()
  completedPage = { items: [visualJob()], total: 1, limit: 50, offset: 0 }
  audioPage = { items: [audioResult()], total: 1, limit: 50, offset: 0 }

  fetchMediaPresets.mockReset().mockResolvedValue({
    ready: true,
    capabilities: [],
    presets: PRESETS,
    gpu_profiles: [],
  })
  fetchMediaJobs.mockReset().mockImplementation(async (query = {}) => {
    if (query.status === 'completed') return completedPage
    return { items: [], total: 0, limit: 20, offset: 0 }
  })
  deleteMediaJob.mockReset().mockResolvedValue(undefined)
  fetchAudioResults.mockReset().mockImplementation(async () => audioPage)
  deleteAudioResult.mockReset().mockResolvedValue(undefined)
})

afterEach(() => {
  vi.useRealTimers()
})

describe('MediaGalleryView', () => {
  it('renders visual jobs and audio results together from payload data', async () => {
    completedPage = {
      items: [
        visualJob(),
        visualJob({
          id: 'job-image-0002',
          kind: 'image',
          preset_id: 'preset-image',
          engine_id: 'engine-b',
          gpu_profile: 'gpu-image',
          gpu_profile_label: '1× Test GPU',
          params: { prompt: 'Mountain sunrise through mist' },
          media_meta: { width: 1024, height: 768 },
        }),
      ],
      total: 2,
      limit: 50,
      offset: 0,
    }
    audioPage = {
      items: [audioResult(), audioResult({ id: 'audio-0002', label: 'Second take' })],
      total: 2,
      limit: 50,
      offset: 0,
    }

    const wrapper = await mountReady()

    expect(wrapper.find('h1').exists()).toBe(false)
    expect(wrapper.get('.page-section__title').text()).toBe('Gallery')
    expect(wrapper.get('#gallery-audio-heading').text()).toBe('Audio')
    expect(wrapper.get('#gallery-visual-heading').text()).toBe('Images & video')
    expect(wrapper.get('[data-testid="gallery-total"]').text()).toBe('4 completed')

    expect(fetchMediaPresets).toHaveBeenCalledTimes(1)
    expect(fetchMediaJobs).toHaveBeenCalledWith({ status: 'completed', limit: 50, offset: 0 })
    expect(fetchAudioResults).toHaveBeenCalledWith({ limit: 50, offset: 0 })

    // Audio cards use the persisted server URL for playback and download.
    const audioCard = wrapper.get('[data-audio-id="audio-0001"]')
    const player = audioCard.get('audio')
    expect(player.attributes('controls')).toBeDefined()
    expect(player.attributes('preload')).toBe('metadata')
    expect(player.attributes('src')).toBe('/api/media/audio-results/audio-0001/audio')
    expect(audioCard.get('h4').text()).toBe('Narration take')
    expect(audioCard.text()).toContain('A calm narrator')
    expect(audioCard.get('.media-card__badges').text()).toBe(
      'Speech · Model A · 2.5s · 24kHz · mono · Jan 2, 2026 · 2.0 KB',
    )
    const download = audioCard.get('[data-testid="audio-gallery-download"]')
    expect(download.element.tagName).toBe('A')
    expect(download.attributes('href')).toBe('/api/media/audio-results/audio-0001/audio')
    expect(download.attributes('download')).toBe('narration.wav')
    expect(audioCard.get('[data-testid="audio-gallery-open"]').exists()).toBe(true)
    expect(audioCard.get('[data-testid="audio-gallery-delete"]').exists()).toBe(true)

    // Visual cards retain the existing native video/image behavior.
    const videoCard = wrapper.get('[data-job-id="job-video-0001"]')
    const video = videoCard.get('video')
    expect(video.attributes('controls')).toBeDefined()
    expect(video.attributes('playsinline')).toBeDefined()
    expect(video.attributes('preload')).toBe('metadata')
    expect(video.attributes('src')).toBe('/api/media/artifacts/job-video-0001')
    expect(videoCard.get('h4').text()).toBe('Video Preset')
    expect(videoCard.text()).toContain('Ocean waves at dusk')
    expect(videoCard.get('[data-testid="gallery-download"]').attributes('href')).toBe(
      '/api/media/artifacts/job-video-0001',
    )
    expect(videoCard.get('[data-testid="gallery-reuse"]').exists()).toBe(true)
    expect(videoCard.get('[data-testid="gallery-delete"]').exists()).toBe(true)

    const imageCard = wrapper.get('[data-job-id="job-image-0002"]')
    expect(imageCard.get('img').attributes('src')).toBe('/api/media/artifacts/job-image-0002')
    expect(imageCard.get('img').attributes('alt')).toContain('Mountain sunrise through mist')
    expect(imageCard.find('video').exists()).toBe(false)

    // No engine names or ids leak into the engine-neutral gallery.
    const text = wrapper.text()
    for (const [engineId, descriptor] of Object.entries(ENGINE_DESCRIPTORS)) {
      expect(text).not.toContain(engineId)
      if (descriptor.label) expect(text).not.toContain(descriptor.label)
    }
  })

  it('shows one intentional empty state while both libraries are loading', async () => {
    let resolveVisual
    let resolveAudio
    fetchMediaJobs.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveVisual = resolve
      }),
    )
    fetchAudioResults.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveAudio = resolve
      }),
    )

    const wrapper = mountGallery()
    await nextTick()
    expect(wrapper.get('[data-testid="gallery-loading"]').exists()).toBe(true)
    expect(wrapper.text()).not.toContain('No completed media yet')

    resolveVisual({ items: [visualJob()], total: 1, limit: 50, offset: 0 })
    await flushPromises()
    expect(wrapper.find('[data-testid="gallery-loading"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="gallery-audio-loading"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="gallery-visual-section"]').text()).toContain('Video Preset')

    resolveAudio({ items: [], total: 0, limit: 50, offset: 0 })
    await flushPromises()
    expect(wrapper.find('[data-testid="gallery-audio-loading"]').exists()).toBe(false)
    expect(wrapper.get('[data-testid="gallery-audio-section"]').text()).toContain(
      'No audio results yet',
    )
  })

  it('shows a unified empty state when neither library has completed media', async () => {
    completedPage = { items: [], total: 0, limit: 50, offset: 0 }
    audioPage = { items: [], total: 0, limit: 50, offset: 0 }

    const wrapper = await mountReady()

    expect(wrapper.find('[data-testid="gallery-empty"]').exists()).toBe(true)
    expect(wrapper.text()).toContain('No completed media yet')
    expect(wrapper.find('[data-testid="gallery-total"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="gallery-audio-section"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="gallery-visual-section"]').exists()).toBe(false)
  })

  it('keeps an audio-only library intentional and labels the empty visual section', async () => {
    completedPage = { items: [], total: 0, limit: 50, offset: 0 }
    audioPage = { items: [audioResult()], total: 1, limit: 50, offset: 0 }

    const wrapper = await mountReady()

    expect(wrapper.find('[data-testid="gallery-audio-section"]').exists()).toBe(true)
    expect(wrapper.find('[data-audio-id="audio-0001"]').exists()).toBe(true)
    const visual = wrapper.get('[data-testid="gallery-visual-section"]')
    expect(visual.text()).toContain('No images or video yet')
    expect(wrapper.text()).not.toContain('No completed media yet')
  })

  it('keeps a visual-only library intentional and labels the empty audio section', async () => {
    completedPage = { items: [visualJob()], total: 1, limit: 50, offset: 0 }
    audioPage = { items: [], total: 0, limit: 50, offset: 0 }

    const wrapper = await mountReady()

    expect(wrapper.find('[data-testid="gallery-visual-section"]').exists()).toBe(true)
    expect(wrapper.find('[data-job-id="job-video-0001"]').exists()).toBe(true)
    const audio = wrapper.get('[data-testid="gallery-audio-section"]')
    expect(audio.text()).toContain('No audio results yet')
    expect(wrapper.text()).not.toContain('No completed media yet')
  })

  it('keeps visual and audio load failures retryable and recovers both independently', async () => {
    let visualCalls = 0
    let audioCalls = 0
    fetchMediaJobs.mockImplementation(async (query = {}) => {
      if (query.status !== 'completed') return { items: [], total: 0, limit: 20, offset: 0 }
      visualCalls += 1
      if (visualCalls === 1) {
        throw { response: { data: { detail: 'Visual store offline' } } }
      }
      return { items: [visualJob()], total: 1, limit: 50, offset: 0 }
    })
    fetchAudioResults.mockImplementation(async () => {
      audioCalls += 1
      if (audioCalls === 1) {
        throw { response: { data: { detail: 'Audio store offline' } } }
      }
      return { items: [audioResult()], total: 1, limit: 50, offset: 0 }
    })

    const wrapper = await mountReady()

    expect(wrapper.get('[data-testid="gallery-visual-error"]').text()).toContain(
      'Visual store offline',
    )
    expect(wrapper.get('[data-testid="gallery-audio-error"]').text()).toContain(
      'Audio store offline',
    )
    expect(wrapper.text()).not.toContain('No completed media yet')
    expect(wrapper.find('[data-testid="gallery-visual-section"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="gallery-audio-section"]').exists()).toBe(false)

    await wrapper.get('[data-testid="gallery-visual-error"] button').trigger('click')
    await flushPromises()
    expect(visualCalls).toBe(2)
    expect(wrapper.find('[data-testid="gallery-visual-error"]').exists()).toBe(false)
    expect(wrapper.find('[data-job-id="job-video-0001"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="gallery-audio-error"]').exists()).toBe(true)

    await wrapper.get('[data-testid="gallery-audio-error"] button').trigger('click')
    await flushPromises()
    expect(audioCalls).toBe(2)
    expect(wrapper.find('[data-testid="gallery-audio-error"]').exists()).toBe(false)
    expect(wrapper.find('[data-audio-id="audio-0001"]').exists()).toBe(true)
  })

  it('refreshes both libraries from the gallery refresh action', async () => {
    const wrapper = await mountReady()
    expect(fetchMediaJobs).toHaveBeenCalledTimes(1)
    expect(fetchAudioResults).toHaveBeenCalledTimes(1)

    await wrapper.get('[data-testid="gallery-refresh"]').trigger('click')
    await flushPromises()

    expect(fetchMediaJobs).toHaveBeenCalledTimes(2)
    expect(fetchAudioResults).toHaveBeenCalledTimes(2)
    expect(wrapper.find('[data-testid="gallery-visual-error"]').exists()).toBe(false)
  })

  it('loads more audio results and visual jobs from their own offsets', async () => {
    completedPage = {
      items: [visualJob()],
      total: 2,
      limit: 50,
      offset: 0,
    }
    audioPage = {
      items: [audioResult()],
      total: 2,
      limit: 50,
      offset: 0,
    }
    fetchMediaJobs.mockImplementation(async (query = {}) => {
      if (query.status !== 'completed') return { items: [], total: 0, limit: 20, offset: 0 }
      if (query.offset === 1) {
        return {
          items: [
            visualJob({
              id: 'job-video-0002',
              params: { prompt: 'Second clip' },
            }),
          ],
          total: 2,
          limit: 50,
          offset: 1,
        }
      }
      return completedPage
    })
    fetchAudioResults.mockImplementation(async (query = {}) => {
      if (query.offset === 1) {
        return {
          items: [audioResult({ id: 'audio-0002', label: 'Second take' })],
          total: 2,
          limit: 50,
          offset: 1,
        }
      }
      return audioPage
    })

    const wrapper = await mountReady()
    expect(wrapper.get('[data-testid="gallery-audio-section"]').text()).toContain(
      'Showing 1 of 2 audio results.',
    )
    expect(wrapper.get('[data-testid="gallery-load-more"]').exists()).toBe(true)

    await wrapper.get('[data-testid="gallery-audio-load-more"]').trigger('click')
    await flushPromises()
    expect(fetchAudioResults).toHaveBeenLastCalledWith({ limit: 50, offset: 1 })
    expect(wrapper.findAll('[data-audio-id]')).toHaveLength(2)
    expect(wrapper.find('[data-testid="gallery-audio-load-more"]').exists()).toBe(false)

    await wrapper.get('[data-testid="gallery-load-more"]').trigger('click')
    await flushPromises()
    expect(fetchMediaJobs).toHaveBeenLastCalledWith({
      status: 'completed',
      limit: 50,
      offset: 1,
    })
    expect(wrapper.findAll('[data-job-id]')).toHaveLength(2)
    expect(wrapper.find('[data-testid="gallery-load-more"]').exists()).toBe(false)
  })

  it('confirms and deletes an audio result, then removes its card', async () => {
    audioPage = {
      items: [audioResult(), audioResult({ id: 'audio-0002', label: 'Second take' })],
      total: 2,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    await wrapper
      .get('[data-audio-id="audio-0001"] [data-testid="audio-gallery-delete"]')
      .trigger('click')
    expect(confirmRequire).toHaveBeenCalledTimes(1)
    expect(deleteAudioResult).not.toHaveBeenCalled()

    const options = confirmRequire.mock.calls[0][0]
    expect(options.header).toBe('Delete audio result')
    expect(options.message).toContain('Narration take')
    expect(options.message).toContain('permanently')
    expect(options.acceptLabel).toBe('Delete audio')
    expect(options.rejectLabel).toBe('Keep audio')

    await options.accept()
    await flushPromises()
    expect(deleteAudioResult).toHaveBeenCalledWith('audio-0001')
    expect(wrapper.find('[data-audio-id="audio-0001"]').exists()).toBe(false)
    expect(wrapper.find('[data-audio-id="audio-0002"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="gallery-audio-section"]').text()).toContain('1 audio result')
    expect(toastSummaries()).toContain('Audio result deleted')
  })

  it('keeps an audio card when deletion is dismissed or fails, and dismisses the error', async () => {
    const wrapper = await mountReady()

    await wrapper.get('[data-testid="audio-gallery-delete"]').trigger('click')
    const dismissed = confirmRequire.mock.calls[0][0]
    dismissed.reject?.()
    dismissed.onHide?.()
    await flushPromises()
    expect(deleteAudioResult).not.toHaveBeenCalled()
    expect(wrapper.find('[data-audio-id="audio-0001"]').exists()).toBe(true)

    deleteAudioResult.mockRejectedValueOnce({
      response: { data: { detail: 'Audio record locked' } },
    })
    await wrapper.get('[data-testid="audio-gallery-delete"]').trigger('click')
    const failing = confirmRequire.mock.calls[1][0]
    await failing.accept()
    await flushPromises()
    expect(wrapper.get('[data-testid="gallery-audio-action-error"]').text()).toContain(
      'Audio record locked',
    )
    expect(wrapper.find('[data-audio-id="audio-0001"]').exists()).toBe(true)
    expect(toastSummaries()).toContain('Delete failed')

    await wrapper.get('[data-testid="gallery-audio-action-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="gallery-audio-action-error"]').exists()).toBe(false)
  })

  it('confirms and deletes a visual job with the shared inline-gallery confirmation', async () => {
    completedPage = {
      items: [
        visualJob(),
        visualJob({ id: 'job-image-0002', kind: 'image', preset_id: 'preset-image' }),
      ],
      total: 2,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    await wrapper
      .get('[data-job-id="job-video-0001"] [data-testid="gallery-delete"]')
      .trigger('click')
    expect(confirmRequire).toHaveBeenCalledTimes(1)
    expect(deleteMediaJob).not.toHaveBeenCalled()

    const options = confirmRequire.mock.calls[0][0]
    expect(options.header).toBe('Delete completed job')
    expect(options.message).toContain('Video job job-vide')
    expect(options.message).toContain('permanently')
    await options.accept()
    await flushPromises()

    expect(deleteMediaJob).toHaveBeenCalledWith('job-video-0001')
    expect(wrapper.find('[data-job-id="job-video-0001"]').exists()).toBe(false)
    expect(wrapper.find('[data-job-id="job-image-0002"]').exists()).toBe(true)
    expect(toastSummaries()).toContain('Completed job deleted')
  })

  it('emits reuse for visual jobs and open-audio with the stored model and task', async () => {
    completedPage = { items: [visualJob()], total: 1, limit: 50, offset: 0 }
    audioPage = { items: [audioResult()], total: 1, limit: 50, offset: 0 }
    const wrapper = await mountReady()

    await wrapper.get('[data-testid="gallery-reuse"]').trigger('click')
    expect(wrapper.emitted('reuse')).toHaveLength(1)
    expect(wrapper.emitted('reuse')[0][0].id).toBe('job-video-0001')

    await wrapper.get('[data-testid="audio-gallery-open"]').trigger('click')
    expect(wrapper.emitted('open-audio')).toHaveLength(1)
    expect(wrapper.emitted('open-audio')[0][0]).toMatchObject({
      model_id: 'model-a',
      task: 'tts',
    })
  })

  it('omits Open audio when a stored result has no model or task metadata', async () => {
    audioPage = {
      items: [audioResult({ model_id: null, task: null, label: 'Untitled clip' })],
      total: 1,
      limit: 50,
      offset: 0,
    }
    const wrapper = await mountReady()

    expect(wrapper.find('[data-testid="audio-gallery-open"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="audio-gallery-download"]').exists()).toBe(true)
    expect(wrapper.find('[data-audio-id="audio-0001"] h4').text()).toBe('Untitled clip')
  })

  it('filters the gallery between audio and images & video with accessible tabs', async () => {
    completedPage = { items: [visualJob()], total: 1, limit: 50, offset: 0 }
    audioPage = { items: [audioResult()], total: 1, limit: 50, offset: 0 }
    const wrapper = await mountReady()

    const tabs = wrapper.findAll('[role="tab"]')
    expect(tabs.map((tab) => tab.text())).toEqual(['All2', 'Audio1', 'Images & video1'])
    expect(tabs[0].attributes('aria-selected')).toBe('true')
    expect(tabs[0].attributes('aria-controls')).toBe('gallery-filter-panel-all')
    expect(wrapper.find('#gallery-filter-panel-all').exists()).toBe(true)

    await tabs[2].trigger('click')
    await nextTick()
    expect(wrapper.find('#gallery-filter-panel-visual').exists()).toBe(true)
    expect(wrapper.find('[data-testid="gallery-visual-section"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="gallery-audio-section"]').exists()).toBe(false)
    expect(wrapper.findAll('[role="tab"]')[2].attributes('aria-selected')).toBe('true')

    await wrapper.findAll('[role="tab"]')[1].trigger('click')
    await nextTick()
    expect(wrapper.find('#gallery-filter-panel-audio').exists()).toBe(true)
    expect(wrapper.find('[data-testid="gallery-audio-section"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="gallery-visual-section"]').exists()).toBe(false)
  })
})
