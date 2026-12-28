import { ref } from 'vue'
import { defineStore } from 'pinia'
import {
  audioResultUrl,
  deleteAudioResult,
  fetchAudioResults,
  uploadAudioResult,
} from '@/api/media'
import { audioResultPrompt } from '@/components/media/audioGalleryFormat'
import { mediaErrorMessage } from '@/stores/media'

export const AUDIO_GALLERY_PAGE_SIZE = 50

function finiteNumber(value) {
  if (value === null || value === undefined || value === '') return null
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

function textOrNull(value) {
  if (typeof value !== 'string') return null
  const text = value.trim()
  return text ? text : null
}

function parseInput(raw) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) return raw
  if (typeof raw === 'string' && raw.trim()) {
    try {
      const parsed = JSON.parse(raw)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed
    } catch {
      // Unreadable persisted input simply has no summary.
    }
  }
  return null
}

export function normalizeAudioResult(raw) {
  if (!raw || typeof raw !== 'object') return null
  const id = String(raw.id ?? '').trim()
  if (!id) return null
  const label = textOrNull(raw.label)
  const filename = textOrNull(raw.filename) || `audio-${id}.wav`
  return {
    ...raw,
    id,
    kind: textOrNull(raw.kind) || 'audio',
    label,
    filename,
    mime_type: textOrNull(raw.mime_type) || 'audio/wav',
    size: finiteNumber(raw.size) ?? 0,
    duration_s: finiteNumber(raw.duration_s ?? raw.duration),
    model_id: textOrNull(raw.model_id),
    model_label: textOrNull(raw.model_label),
    task: textOrNull(raw.task),
    task_label: textOrNull(raw.task_label),
    prompt: textOrNull(raw.prompt),
    input: parseInput(raw.input ?? raw.input_json),
    sample_rate: finiteNumber(raw.sample_rate),
    channels: finiteNumber(raw.channels),
    created_at: typeof raw.created_at === 'string' ? raw.created_at : '',
    url: textOrNull(raw.url) || audioResultUrl(id),
  }
}

export function normalizeAudioResultList(payload) {
  const items = Array.isArray(payload?.items)
    ? payload.items.map(normalizeAudioResult).filter(Boolean)
    : []
  const total = Number(payload?.total)
  const limit = Number(payload?.limit)
  const offset = Number(payload?.offset)
  return {
    items,
    total: Number.isFinite(total) && total >= 0 ? total : items.length,
    limit: Number.isFinite(limit) && limit > 0 ? limit : AUDIO_GALLERY_PAGE_SIZE,
    offset: Number.isFinite(offset) && offset >= 0 ? offset : 0,
  }
}

export const useAudioGalleryStore = defineStore('audioGallery', () => {
  const items = ref([])
  const total = ref(0)
  const limit = ref(AUDIO_GALLERY_PAGE_SIZE)
  const loading = ref(false)
  const loadingMore = ref(false)
  const loaded = ref(false)
  const error = ref('')
  const deletingId = ref('')
  const deleteError = ref('')

  let fetchPending = false
  let sequence = 0

  function reset() {
    sequence += 1
    fetchPending = false
    items.value = []
    total.value = 0
    limit.value = AUDIO_GALLERY_PAGE_SIZE
    loading.value = false
    loadingMore.value = false
    loaded.value = false
    error.value = ''
    deletingId.value = ''
    deleteError.value = ''
  }

  /** Append a page of results without duplicating ids already shown. */
  function append(rawItems, { total: nextTotal = null } = {}) {
    const normalized = (Array.isArray(rawItems) ? rawItems : [])
      .map(normalizeAudioResult)
      .filter(Boolean)
    const known = new Set(items.value.map((item) => item.id))
    const fresh = normalized.filter((item) => !known.has(item.id))
    if (fresh.length) items.value = items.value.concat(fresh)
    if (nextTotal !== null && Number.isFinite(Number(nextTotal))) {
      total.value = Math.max(Number(nextTotal), items.value.length)
    }
    return fresh
  }

  async function fetch() {
    if (loading.value) {
      fetchPending = true
      return false
    }
    loading.value = true
    error.value = ''
    const requestId = sequence
    try {
      const page = normalizeAudioResultList(
        await fetchAudioResults({ limit: AUDIO_GALLERY_PAGE_SIZE, offset: 0 }),
      )
      if (requestId !== sequence) return false
      items.value = page.items
      total.value = page.total
      limit.value = page.limit
      loaded.value = true
      return true
    } catch (cause) {
      if (requestId === sequence) {
        error.value = mediaErrorMessage(
          cause,
          'Audio results could not be loaded. Retry to refresh the gallery.',
        )
      }
      return false
    } finally {
      loading.value = false
      if (fetchPending && requestId === sequence) {
        fetchPending = false
        fetch()
      }
    }
  }

  async function loadMore() {
    if (loading.value || loadingMore.value) return false
    if (!loaded.value || items.value.length >= total.value) return false
    loadingMore.value = true
    error.value = ''
    const requestId = sequence
    try {
      const page = normalizeAudioResultList(
        await fetchAudioResults({
          limit: AUDIO_GALLERY_PAGE_SIZE,
          offset: items.value.length,
        }),
      )
      if (requestId !== sequence) return false
      append(page.items, { total: page.total })
      limit.value = page.limit
      return true
    } catch (cause) {
      if (requestId === sequence) {
        error.value = mediaErrorMessage(
          cause,
          'More audio results could not be loaded. Retry to continue.',
        )
      }
      return false
    } finally {
      loadingMore.value = false
    }
  }

  /**
   * Upload one audio clip and prepend the persisted item. Throws on failure so
   * callers can surface a non-blocking warning without losing the local result.
   */
  async function saveResult(payload = {}) {
    const blob = payload?.blob
    if (!(blob instanceof Blob)) {
      throw new Error('An audio clip is required to save a result to the gallery.')
    }
    const input = parseInput(payload.input)
    const prompt = textOrNull(payload.prompt) || audioResultPrompt(input) || null
    const created = await uploadAudioResult({
      blob,
      filename: textOrNull(payload.filename) || 'audio.wav',
      label: textOrNull(payload.label),
      model_id: textOrNull(payload.model_id),
      model_label: textOrNull(payload.model_label),
      task: textOrNull(payload.task),
      task_label: textOrNull(payload.task_label),
      prompt,
      input,
      sample_rate: finiteNumber(payload.sample_rate),
      channels: finiteNumber(payload.channels),
    })
    const item = normalizeAudioResult(created)
    if (!item) throw new Error('The audio result response did not include an id.')
    items.value = [item, ...items.value.filter((existing) => existing.id !== item.id)]
    total.value = Math.max(total.value + 1, items.value.length)
    loaded.value = true
    return item
  }

  async function remove(id) {
    if (!id || deletingId.value) return false
    deletingId.value = id
    deleteError.value = ''
    try {
      await deleteAudioResult(id)
      const before = items.value.length
      items.value = items.value.filter((item) => item.id !== id)
      const removed = before - items.value.length
      if (removed) total.value = Math.max(0, total.value - removed)
      return true
    } catch (cause) {
      deleteError.value = mediaErrorMessage(
        cause,
        'The audio result could not be deleted. Refresh the gallery and try again.',
      )
      return false
    } finally {
      deletingId.value = ''
    }
  }

  function clearError() {
    error.value = ''
  }

  function clearDeleteError() {
    deleteError.value = ''
  }

  return {
    items,
    total,
    limit,
    loading,
    loadingMore,
    loaded,
    error,
    deletingId,
    deleteError,
    fetch,
    loadMore,
    reset,
    append,
    saveResult,
    remove,
    clearError,
    clearDeleteError,
  }
})
