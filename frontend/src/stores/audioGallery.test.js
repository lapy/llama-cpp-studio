import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'

const { getMock, postMock, deleteMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  postMock: vi.fn(),
  deleteMock: vi.fn(),
}))

vi.mock('@/api/client.js', () => ({
  default: {
    get: (...args) => getMock(...args),
    post: (...args) => postMock(...args),
    delete: (...args) => deleteMock(...args),
  },
}))

import {
  audioResultPrompt,
  formatAudioDuration,
  formatAudioChannels,
  audioResultBadges,
  audioResultSummary,
  audioResultTitle,
} from '@/components/media/audioGalleryFormat'
import { audioResultUrl, buildAudioResultForm } from '@/api/media'
import {
  normalizeAudioResult,
  normalizeAudioResultList,
  useAudioGalleryStore,
} from './audioGallery'

const BLOB = () => new Blob(['fake-wav-bytes'], { type: 'audio/wav' })

function rawAudioItem(overrides = {}) {
  return {
    id: 'audio-0001',
    kind: 'audio',
    label: 'Speech',
    filename: 'speech.wav',
    mime_type: 'audio/wav',
    size: 12345,
    duration_s: 2.5,
    model_id: 'model-a',
    model_label: 'Model A',
    task: 'tts',
    task_label: 'Speech',
    prompt: 'Hello there',
    input: { text: 'Hello there' },
    sample_rate: 24000,
    channels: 1,
    created_at: '2026-01-02T03:04:05.000Z',
    url: '/api/media/audio-results/audio-0001/audio',
    ...overrides,
  }
}

describe('audioGallery store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    getMock.mockReset()
    postMock.mockReset()
    deleteMock.mockReset()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('loads the first page newest-first and normalizes missing URLs', async () => {
    getMock.mockResolvedValueOnce({
      data: {
        items: [
          rawAudioItem(),
          rawAudioItem({ id: 'audio-0002', url: undefined, label: null, created_at: '2026-01-01' }),
        ],
        total: 3,
        limit: 50,
        offset: 0,
      },
    })
    const store = useAudioGalleryStore()

    await store.fetch()

    expect(getMock).toHaveBeenCalledWith('/api/media/audio-results', {
      params: { limit: 50, offset: 0 },
    })
    expect(store.items.map((item) => item.id)).toEqual(['audio-0001', 'audio-0002'])
    expect(store.items[1].url).toBe('/api/media/audio-results/audio-0002/audio')
    expect(store.items[1].label).toBeNull()
    expect(store.total).toBe(3)
    expect(store.loaded).toBe(true)
    expect(store.loading).toBe(false)
    expect(store.error).toBe('')
  })

  it('loads more results from the current offset and deduplicates ids', async () => {
    getMock
      .mockResolvedValueOnce({
        data: { items: [rawAudioItem()], total: 2, limit: 50, offset: 0 },
      })
      .mockResolvedValueOnce({
        data: {
          items: [rawAudioItem(), rawAudioItem({ id: 'audio-0002' })],
          total: 2,
          limit: 50,
          offset: 1,
        },
      })
    const store = useAudioGalleryStore()
    await store.fetch()

    await store.loadMore()

    expect(getMock).toHaveBeenLastCalledWith('/api/media/audio-results', {
      params: { limit: 50, offset: 1 },
    })
    expect(store.items.map((item) => item.id)).toEqual(['audio-0001', 'audio-0002'])
    expect(store.total).toBe(2)
    expect(store.loadingMore).toBe(false)
    // Nothing remains to load once every result is displayed.
    expect(await store.loadMore()).toBe(false)
    expect(getMock).toHaveBeenCalledTimes(2)
  })

  it('surfaces fetch errors, keeps them retryable, and clears them on success', async () => {
    getMock.mockRejectedValueOnce({ response: { data: { detail: 'Audio library offline' } } })
    const store = useAudioGalleryStore()

    expect(await store.fetch()).toBe(false)
    expect(store.error).toContain('Audio library offline')
    expect(store.loaded).toBe(false)
    expect(store.items).toEqual([])

    getMock.mockResolvedValueOnce({
      data: { items: [rawAudioItem()], total: 1, limit: 50, offset: 0 },
    })
    expect(await store.fetch()).toBe(true)
    expect(store.error).toBe('')
    expect(store.items).toHaveLength(1)
  })

  it('saveResult uploads every contract field as FormData and prepends the saved item', async () => {
    postMock.mockResolvedValueOnce({
      data: rawAudioItem({
        id: 'audio-new',
        label: 'Speech',
        filename: 'speech.wav',
        prompt: 'Hello from the prompt field',
        input: { prompt: 'Hello from the prompt field', voice_ref: 'calm' },
      }),
    })
    const store = useAudioGalleryStore()
    const blob = BLOB()

    const saved = await store.saveResult({
      blob,
      filename: 'speech.wav',
      label: 'Speech',
      model_id: 'model-a',
      model_label: 'Model A',
      task: 'tts',
      task_label: 'Speech',
      input: { prompt: 'Hello from the prompt field', voice_ref: 'calm' },
      sample_rate: 24000,
      channels: 1,
    })

    expect(postMock).toHaveBeenCalledTimes(1)
    const [url, form] = postMock.mock.calls[0]
    expect(url).toBe('/api/media/audio-results')
    expect(form).toBeInstanceOf(FormData)
    expect(form.get('label')).toBe('Speech')
    expect(form.get('filename')).toBe('speech.wav')
    expect(form.get('model_id')).toBe('model-a')
    expect(form.get('model_label')).toBe('Model A')
    expect(form.get('task')).toBe('tts')
    expect(form.get('task_label')).toBe('Speech')
    expect(form.get('prompt')).toBe('Hello from the prompt field')
    expect(form.get('input_json')).toBe(
      JSON.stringify({ prompt: 'Hello from the prompt field', voice_ref: 'calm' }),
    )
    expect(form.get('sample_rate')).toBe('24000')
    expect(form.get('channels')).toBe('1')
    const uploaded = form.get('file')
    expect(uploaded).toBeTruthy()
    expect(uploaded.name).toBe('speech.wav')
    expect(saved.id).toBe('audio-new')
    expect(store.items[0].id).toBe('audio-new')
    expect(store.total).toBe(1)
    expect(store.loaded).toBe(true)
  })

  it('derives a prompt from common request fields when none is supplied', async () => {
    postMock.mockResolvedValueOnce({ data: rawAudioItem({ id: 'audio-derived' }) })
    const store = useAudioGalleryStore()

    await store.saveResult({
      blob: BLOB(),
      label: 'Music',
      task: 'gen',
      input: { description: 'A warm synth pad', lyrics: 'la la la' },
    })

    const form = postMock.mock.calls[0][1]
    expect(form.get('prompt')).toBe('A warm synth pad')
    expect(form.get('input_json')).toContain('warm synth pad')
    expect(audioResultPrompt({ lyrics: 'la la la' })).toBe('la la la')
    expect(audioResultPrompt({ prompt: '  ', text: 'text first', input: 'later' })).toBe(
      'text first',
    )
    expect(audioResultPrompt({ voice: 'calm' })).toBeNull()
  })

  it('throws save failures without corrupting the existing list', async () => {
    const store = useAudioGalleryStore()
    getMock.mockResolvedValueOnce({
      data: { items: [rawAudioItem()], total: 1, limit: 50, offset: 0 },
    })
    await store.fetch()
    postMock.mockRejectedValueOnce({ response: { data: { detail: 'Disk full' } } })

    await expect(store.saveResult({ blob: BLOB(), label: 'Speech' })).rejects.toMatchObject({
      response: { data: { detail: 'Disk full' } },
    })
    expect(store.items.map((item) => item.id)).toEqual(['audio-0001'])
    expect(store.total).toBe(1)
  })

  it('removes a result after confirmation and exposes delete failures', async () => {
    getMock.mockResolvedValueOnce({
      data: {
        items: [rawAudioItem(), rawAudioItem({ id: 'audio-0002' })],
        total: 2,
        limit: 50,
        offset: 0,
      },
    })
    deleteMock.mockResolvedValueOnce({ data: undefined })
    const store = useAudioGalleryStore()
    await store.fetch()

    expect(await store.remove('audio-0001')).toBe(true)
    expect(deleteMock).toHaveBeenCalledWith('/api/media/audio-results/audio-0001')
    expect(store.items.map((item) => item.id)).toEqual(['audio-0002'])
    expect(store.total).toBe(1)
    expect(store.deletingId).toBe('')

    deleteMock.mockRejectedValueOnce({ response: { data: { detail: 'Result is locked' } } })
    expect(await store.remove('audio-0002')).toBe(false)
    expect(store.items.map((item) => item.id)).toEqual(['audio-0002'])
    expect(store.deleteError).toContain('Result is locked')
    expect(store.total).toBe(1)
  })

  it('reset clears state and ignores an in-flight response', async () => {
    let resolveRequest
    getMock.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveRequest = resolve
      }),
    )
    const store = useAudioGalleryStore()
    const pending = store.fetch()
    expect(store.loading).toBe(true)
    store.reset()
    expect(store.loading).toBe(false)
    expect(store.items).toEqual([])
    resolveRequest({
      data: { items: [rawAudioItem()], total: 1, limit: 50, offset: 0 },
    })
    await pending
    expect(store.items).toEqual([])
    expect(store.loaded).toBe(false)
  })

  it('exposes typed normalization and format helpers', () => {
    expect(audioResultUrl('a b')).toBe('/api/media/audio-results/a%20b/audio')
    expect(normalizeAudioResult({ id: ' ' })).toBeNull()
    expect(normalizeAudioResultList({ items: [{ id: 'x' }], total: 1 })).toMatchObject({
      total: 1,
      limit: 50,
      offset: 0,
      items: [{ id: 'x', url: '/api/media/audio-results/x/audio', kind: 'audio' }],
    })
    const form = buildAudioResultForm({ blob: BLOB(), filename: 'clip.wav' })
    expect(form.get('input_json')).toBeNull()
    expect(form.get('prompt')).toBeNull()
    expect(formatAudioDuration(2.5)).toBe('2.5s')
    expect(formatAudioDuration(75)).toBe('1m 15s')
    expect(formatAudioDuration(0)).toBe('')
    expect(formatAudioChannels(1)).toBe('mono')
    expect(formatAudioChannels(2)).toBe('stereo')
    expect(audioResultTitle({ label: 'Take 1' })).toBe('Take 1')
    expect(audioResultTitle({ task_label: 'Speech' })).toBe('Speech')
    expect(audioResultTitle({})).toBe('Audio result')
    expect(audioResultSummary({ prompt: 'Say this' })).toBe('Say this')
    expect(audioResultSummary({ input: { text: 'From text' } })).toBe('From text')
    expect(audioResultSummary({ input: { voice: 'calm', seed: 7 } })).toBe('Voice: calm · Seed: 7')
    const badges = audioResultBadges({
      task_label: 'Speech',
      model_label: 'Model A',
      duration_s: 2.5,
      sample_rate: 24000,
      channels: 1,
      created_at: '2026-01-02T03:04:05.000Z',
      size: 2048,
    })
    expect(badges.map((badge) => badge.label)).toEqual([
      'Speech',
      'Model A',
      '2.5s',
      '24kHz',
      'mono',
      'Jan 2, 2026',
      '2.0 KB',
    ])
  })
})
