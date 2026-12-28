import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import {
  cancelMediaJob,
  createMediaJob,
  deleteMediaJob,
  fetchMediaJob,
  fetchMediaJobs,
  fetchMediaPresets,
  mediaAssetUrl,
  mediaJobEventsUrl,
  uploadMediaAsset,
} from '@/api/media'
import {
  isActiveMediaStatus,
  isTerminalMediaStatus,
  mediaKindLabel,
} from '@/components/media/mediaFormat'

export const GALLERY_PAGE_SIZE = 50
export const ACTIVE_SCAN_LIMIT = 20
export const MAX_LOG_LINES = 2000
export const RECONNECT_ATTEMPTS = 5
export const RECONNECT_BASE_MS = 1000
export const RECONNECT_MAX_MS = 8000

const STREAM_EVENTS = ['snapshot', 'progress', 'log', 'done', 'status']

function decodeJson(value, fallback = null) {
  if (value === null || value === undefined) return fallback
  if (typeof value === 'object') return value
  if (typeof value !== 'string') return fallback
  const text = value.trim()
  if (!text) return fallback
  try {
    return JSON.parse(text)
  } catch {
    return fallback
  }
}

function asObject(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : null
}

/** Readable message from the API's `{detail}` error shape or a JS error. */
export function mediaErrorMessage(error, fallback) {
  const detail = error?.response?.data?.detail
  if (typeof detail === 'string' && detail.trim()) return detail.trim()
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) =>
        typeof item === 'string' ? item : (item?.msg ?? item?.message ?? '').toString().trim(),
      )
      .filter(Boolean)
    if (messages.length) return messages.join(' ')
  }
  const detailObject = asObject(detail)
  if (detailObject) {
    if (typeof detailObject.message === 'string' && detailObject.message.trim()) {
      return detailObject.message.trim()
    }
    if (typeof detailObject.code === 'string' && detailObject.code.trim()) {
      return detailObject.code.trim()
    }
  }
  if (typeof error?.message === 'string' && error.message.trim()) return error.message.trim()
  return fallback
}

export function normalizeMediaProgress(raw) {
  const source = asObject(raw)
  if (!source) return null
  const step = Number(source.step)
  const total = Number(source.total_steps)
  const elapsed = Number(source.elapsed_s)
  return {
    ...source,
    stage: typeof source.stage === 'string' ? source.stage : '',
    step: source.step !== null && source.step !== undefined && Number.isFinite(step) ? step : null,
    total_steps:
      source.total_steps !== null && source.total_steps !== undefined && Number.isFinite(total)
        ? total
        : null,
    elapsed_s: Number.isFinite(elapsed) ? elapsed : 0,
    message: source.message ?? null,
  }
}

/** Normalize one job payload (list item, SSE snapshot, create/cancel result). */
export function normalizeMediaJob(raw) {
  if (!raw || typeof raw !== 'object') return null
  const id = String(raw.id ?? '').trim()
  if (!id) return null
  const paramsJson = asObject(decodeJson(raw.params_json, null)) || {}
  const params = { ...paramsJson, ...(asObject(raw.params) || {}) }
  const progressSource = asObject(raw.progress) || asObject(decodeJson(raw.progress_json, null))
  const mediaMetaSource =
    asObject(raw.media_meta) || asObject(decodeJson(raw.media_meta_json, null))
  return {
    ...raw,
    id,
    kind: String(raw.kind ?? ''),
    status: String(raw.status ?? ''),
    preset_id: String(raw.preset_id ?? ''),
    engine_id: String(raw.engine_id ?? ''),
    gpu_profile: String(raw.gpu_profile ?? ''),
    gpu_profile_label: raw.gpu_profile_label == null ? null : String(raw.gpu_profile_label),
    params,
    progress: normalizeMediaProgress(progressSource),
    media_meta: mediaMetaSource,
    artifact_url: typeof raw.artifact_url === 'string' ? raw.artifact_url : null,
    events_url: typeof raw.events_url === 'string' ? raw.events_url : null,
    error: raw.error == null ? null : String(raw.error),
  }
}

function mergeJob(base, incoming) {
  if (!incoming || typeof incoming !== 'object') return normalizeMediaJob(base)
  const merged = { ...(base || {}), ...incoming }
  if (base) {
    if (!('params' in incoming) && !('params_json' in incoming)) merged.params = base.params
    if (!('progress' in incoming) && !('progress_json' in incoming)) merged.progress = base.progress
    if (!('media_meta' in incoming) && !('media_meta_json' in incoming)) {
      merged.media_meta = base.media_meta
    }
  }
  return normalizeMediaJob(merged)
}

export function normalizeMediaJobList(payload) {
  const items = Array.isArray(payload?.items)
    ? payload.items.map(normalizeMediaJob).filter(Boolean)
    : []
  const total = Number(payload?.total)
  const limit = Number(payload?.limit)
  const offset = Number(payload?.offset)
  return {
    items,
    total: Number.isFinite(total) && total >= 0 ? total : items.length,
    limit: Number.isFinite(limit) && limit > 0 ? limit : GALLERY_PAGE_SIZE,
    offset: Number.isFinite(offset) && offset >= 0 ? offset : 0,
  }
}

function normalizeCapabilities(raw) {
  if (Array.isArray(raw)) return raw.filter((item) => item && typeof item === 'object')
  const map = asObject(raw)
  if (!map) return []
  return Object.entries(map).map(([engineId, item]) => ({
    engine_id: engineId,
    ...(asObject(item) || {}),
  }))
}

export function normalizeMediaLogEntry(entry) {
  if (entry === null || entry === undefined) return ''
  if (typeof entry === 'string') return entry
  if (typeof entry !== 'object') return String(entry)
  const text = entry.line ?? entry.text ?? entry.message ?? entry.msg
  if (text === null || text === undefined) return ''
  const line = String(text)
  const stream = typeof entry.stream === 'string' ? entry.stream.trim().toLowerCase() : ''
  if (stream === 'stdout' || stream === 'stderr') {
    return line.toLowerCase().startsWith(`${stream}:`) ? line : `${stream}: ${line}`
  }
  return line
}

function logEntriesFromPayload(payload) {
  if (payload === null || payload === undefined) return []
  if (typeof payload === 'string') return [payload]
  if (Array.isArray(payload)) return payload.flatMap(logEntriesFromPayload)
  if (typeof payload !== 'object') return [String(payload)]
  if (Array.isArray(payload.logs)) return payload.logs.flatMap(logEntriesFromPayload)
  if (Array.isArray(payload.lines)) return payload.lines.flatMap(logEntriesFromPayload)
  if (payload.payload && payload.line == null && payload.text == null) {
    return logEntriesFromPayload(payload.payload)
  }
  if (payload.log && typeof payload.log === 'object' && payload.line == null) {
    return logEntriesFromPayload(payload.log)
  }
  const line = normalizeMediaLogEntry(payload)
  return line === '' ? [] : [line]
}

function parseEventPayload(event) {
  if (event === null || event === undefined) return null
  const raw = typeof event === 'object' && 'data' in event ? event.data : event
  if (typeof raw === 'string') {
    const text = raw.trim()
    if (!text) return null
    try {
      return JSON.parse(text)
    } catch {
      return text
    }
  }
  return raw
}

export const useMediaStore = defineStore('media', () => {
  // Presets / capabilities / GPU profiles
  const presets = ref([])
  const capabilities = ref([])
  const gpuProfiles = ref([])
  const presetsReady = ref(false)
  const presetsLoaded = ref(false)
  const presetsLoading = ref(false)
  const presetsError = ref('')

  // Completed gallery
  const jobs = ref([])
  const jobsTotal = ref(0)
  const jobsLimit = ref(GALLERY_PAGE_SIZE)
  const jobsLoaded = ref(false)
  const jobsLoading = ref(false)
  const jobsLoadingMore = ref(false)
  const jobsError = ref('')

  // Active run + live SSE state
  const activeJob = ref(null)
  const progress = ref(null)
  const logs = ref([])
  const done = ref(false)
  const connectionState = ref('idle')
  const connectionError = ref('')
  const activeLookupLoading = ref(true)
  const activeLookupError = ref('')
  const finishedJob = ref(null)

  // Action state
  const submitting = ref(false)
  const submitError = ref('')
  const cancelling = ref(false)
  const cancelError = ref('')
  const deletingJobId = ref('')
  const deleteError = ref('')
  const uploadingAssets = ref(0)

  const uploading = computed(() => uploadingAssets.value > 0)

  // EventSource lifecycle is per store instance (per Pinia).
  let eventSource = null
  let reconnectTimer = null
  let reconnectAttempt = 0
  let trackedJobId = ''
  let completedJobId = ''
  let galleryRefreshPending = false
  let presetsRefreshPending = false

  function clearReconnectTimer() {
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer)
      reconnectTimer = null
    }
  }

  function closeEventSource() {
    clearReconnectTimer()
    if (!eventSource) return
    const source = eventSource
    eventSource = null
    source.onopen = null
    source.onerror = null
    source.onmessage = null
    try {
      source.close()
    } catch {
      // A source that is already closed cannot fail further.
    }
  }

  function disposeEvents({ clearState = false } = {}) {
    closeEventSource()
    if (clearState) {
      connectionState.value = 'idle'
      connectionError.value = ''
    }
  }

  /** Close the stream without forgetting the active job (route unmount). */
  function closeEvents() {
    disposeEvents({ clearState: true })
    trackedJobId = ''
  }

  function appendLogs(entries) {
    if (!Array.isArray(entries) || !entries.length) return
    const next = logs.value.concat(entries)
    logs.value = next.length > MAX_LOG_LINES ? next.slice(next.length - MAX_LOG_LINES) : next
  }

  function scheduleReconnect() {
    clearReconnectTimer()
    if (done.value || !trackedJobId) return
    if (reconnectAttempt >= RECONNECT_ATTEMPTS) {
      connectionState.value = 'failed'
      connectionError.value =
        'Live updates disconnected. Retry to reconnect to the active run, or refresh the page.'
      return
    }
    reconnectAttempt += 1
    const delay = Math.min(RECONNECT_BASE_MS * 2 ** (reconnectAttempt - 1), RECONNECT_MAX_MS)
    connectionState.value = 'retrying'
    connectionError.value = 'Live updates interrupted. Reconnecting…'
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null
      if (done.value || !trackedJobId) return
      attachEventSource(trackedJobId)
    }, delay)
  }

  function attachEventSource(id) {
    const Source = typeof globalThis !== 'undefined' ? globalThis.EventSource : undefined
    if (typeof Source !== 'function') {
      connectionState.value = 'failed'
      connectionError.value =
        'Live updates are not supported in this browser. Refresh the run to check its status.'
      return
    }
    closeEventSource()
    const currentJob = activeJob.value && activeJob.value.id === id ? activeJob.value : null
    const url = currentJob?.events_url || mediaJobEventsUrl(id)
    let source
    try {
      source = new Source(url, { withCredentials: true })
    } catch {
      scheduleReconnect()
      return
    }
    eventSource = source
    connectionState.value = reconnectAttempt > 0 ? 'retrying' : 'connecting'
    const isCurrent = () => eventSource === source && trackedJobId === id

    source.onopen = () => {
      if (!isCurrent()) return
      reconnectAttempt = 0
      connectionState.value = 'connected'
      connectionError.value = ''
    }
    source.onmessage = (event) => {
      if (!isCurrent()) return
      handleGenericEvent(parseEventPayload(event))
    }
    if (typeof source.addEventListener === 'function') {
      for (const name of STREAM_EVENTS) {
        source.addEventListener(name, (event) => {
          if (!isCurrent()) return
          handleNamedEvent(name, parseEventPayload(event))
        })
      }
    }
    source.onerror = () => {
      if (!isCurrent()) return
      if (done.value) {
        disposeEvents({ clearState: true })
        return
      }
      // Take over reconnection so attempts are bounded and retryable.
      try {
        source.close()
      } catch {
        // Ignore close failures on an already broken stream.
      }
      if (eventSource === source) eventSource = null
      scheduleReconnect()
    }
  }

  function handleNamedEvent(name, payload) {
    if (name === 'snapshot') applySnapshot(payload)
    else if (name === 'progress') handleProgressEvent(payload)
    else if (name === 'log') handleLogEvent(payload)
    else if (name === 'done') handleDoneEvent(payload)
    else if (name === 'status') handleStatusEvent(payload)
  }

  function handleGenericEvent(payload) {
    if (payload === null || payload === undefined) return
    if (typeof payload === 'string') {
      appendLogs([payload])
      return
    }
    if (typeof payload !== 'object') return
    if ('job' in payload || 'logs' in payload || 'done' in payload || 'terminal' in payload) {
      applySnapshot(payload)
      return
    }
    if (typeof payload.status === 'string') {
      handleStatusEvent(payload)
      return
    }
    if (
      'stage' in payload ||
      'step' in payload ||
      'total_steps' in payload ||
      'progress' in payload
    ) {
      handleProgressEvent(payload)
      return
    }
    appendLogs(logEntriesFromPayload(payload))
  }

  function applySnapshot(payload) {
    const snapshot = asObject(payload) || {}
    const doneObject = asObject(snapshot.done)
    const rawJob = asObject(snapshot.job) || doneObject || (snapshot.id ? snapshot : null)
    let job = rawJob ? mergeJob(activeJob.value, rawJob) : activeJob.value
    if (job) {
      activeJob.value = job
      if (job.id) trackedJobId = job.id
    }
    if (
      typeof snapshot.status === 'string' &&
      snapshot.status &&
      job &&
      job.status !== snapshot.status
    ) {
      job = { ...job, status: snapshot.status }
      activeJob.value = job
    }
    const snapshotProgress = asObject(snapshot.progress)
    if (snapshotProgress && Object.keys(snapshotProgress).length) {
      progress.value = normalizeMediaProgress(snapshotProgress)
    } else if (job?.progress) {
      progress.value = normalizeMediaProgress(job.progress)
    }
    if (Array.isArray(snapshot.logs)) {
      logs.value = logEntriesFromPayload(snapshot.logs).slice(-MAX_LOG_LINES)
    }
    if (!done.value) {
      connectionState.value = 'connected'
      connectionError.value = ''
      reconnectAttempt = 0
    }
    const isDone =
      snapshot.done === true ||
      snapshot.terminal === true ||
      Boolean(doneObject) ||
      isTerminalMediaStatus(job?.status) ||
      isTerminalMediaStatus(snapshot.status)
    if (isDone) finishJob(doneObject ? mergeJob(job, doneObject) : job)
  }

  function handleProgressEvent(payload) {
    if (!payload || typeof payload !== 'object') return
    let body = payload
    let jobUpdate = null
    if (asObject(payload.job)) jobUpdate = mergeJob(activeJob.value, payload.job)
    if (asObject(payload.progress)) body = payload.progress
    if (jobUpdate) {
      activeJob.value = jobUpdate
      if (isTerminalMediaStatus(jobUpdate.status)) {
        finishJob(jobUpdate)
        return
      }
    }
    if (
      body &&
      typeof body === 'object' &&
      ('stage' in body ||
        'step' in body ||
        'total_steps' in body ||
        'elapsed_s' in body ||
        'percent' in body ||
        'message' in body)
    ) {
      progress.value = normalizeMediaProgress(body)
    }
    if (payload.done === true || payload.terminal === true) finishJob(activeJob.value)
  }

  function handleLogEvent(payload) {
    appendLogs(logEntriesFromPayload(payload))
  }

  function handleDoneEvent(payload) {
    const wrapper = asObject(payload)
    const rawJob = asObject(wrapper?.job) || (wrapper?.id ? wrapper : payload)
    const job = mergeJob(activeJob.value, rawJob)
    if (job) activeJob.value = job
    const doneProgress = asObject(wrapper?.progress)
    if (doneProgress) progress.value = normalizeMediaProgress(doneProgress)
    else if (job?.progress) progress.value = normalizeMediaProgress(job.progress)
    if (Array.isArray(wrapper?.logs)) {
      logs.value = logEntriesFromPayload(wrapper.logs).slice(-MAX_LOG_LINES)
    }
    finishJob(job || activeJob.value)
  }

  function handleStatusEvent(payload) {
    if (payload === null || payload === undefined) return
    if (typeof payload === 'string') {
      if (!activeJob.value) return
      activeJob.value = { ...activeJob.value, status: payload }
      if (isTerminalMediaStatus(payload)) finishJob(activeJob.value)
      return
    }
    if (typeof payload !== 'object') return
    let status = typeof payload.status === 'string' ? payload.status : ''
    if (asObject(payload.job)) {
      const job = mergeJob(activeJob.value, payload.job)
      activeJob.value = job
      status = status || job.status
      if (isTerminalMediaStatus(job.status)) {
        finishJob(job)
        return
      }
    }
    const current = activeJob.value
    if (!current) return
    if (asObject(payload.progress)) progress.value = normalizeMediaProgress(payload.progress)
    if (!status) return
    const next = { ...current, status }
    if (payload.error !== undefined) next.error = payload.error
    if (payload.finished_at !== undefined) next.finished_at = payload.finished_at
    activeJob.value = next
    if (isTerminalMediaStatus(status)) finishJob(next)
  }

  function finishJob(job) {
    const normalized = mergeJob(activeJob.value, job) || normalizeMediaJob(job)
    if (!normalized) return
    const alreadyFinished = done.value && completedJobId === normalized.id
    activeJob.value = normalized
    if (normalized.progress) progress.value = normalizeMediaProgress(normalized.progress)
    done.value = true
    disposeEvents({ clearState: true })
    trackedJobId = ''
    if (alreadyFinished) return
    completedJobId = normalized.id
    finishedJob.value = normalized
    // The gallery and the lease/eviction badge both change once a job settles.
    loadCompletedJobs()
    loadPresets()
  }

  function connectToJob(job) {
    const normalized = normalizeMediaJob(job)
    if (!normalized?.id) return null
    disposeEvents({ clearState: true })
    trackedJobId = normalized.id
    completedJobId = ''
    done.value = false
    finishedJob.value = null
    connectionError.value = ''
    reconnectAttempt = 0
    cancelError.value = ''
    activeJob.value = normalized
    progress.value = normalizeMediaProgress(normalized.progress)
    logs.value = []
    if (isTerminalMediaStatus(normalized.status)) {
      finishJob(normalized)
      return normalized
    }
    attachEventSource(normalized.id)
    return normalized
  }

  function reconnectActiveJob() {
    const id = activeJob.value?.id
    if (!id || done.value) return
    reconnectAttempt = 0
    connectionError.value = ''
    connectionState.value = 'connecting'
    disposeEvents()
    attachEventSource(id)
  }

  /** Retry after the bounded stream retries are exhausted: resync then reconnect. */
  async function retryLiveUpdates() {
    const id = activeJob.value?.id
    if (!id || done.value) return
    connectionError.value = ''
    try {
      const fresh = normalizeMediaJob(await fetchMediaJob(id))
      if (fresh) {
        activeJob.value = mergeJob(activeJob.value, fresh)
        if (fresh.progress) progress.value = normalizeMediaProgress(fresh.progress)
        if (isTerminalMediaStatus(fresh.status)) {
          finishJob(fresh)
          return
        }
      }
    } catch {
      // The stream can still be retried when the status read fails.
    }
    reconnectAttempt = 0
    connectionState.value = 'connecting'
    disposeEvents()
    attachEventSource(id)
  }

  async function loadPresets({ refresh = false } = {}) {
    if (presetsLoading.value) {
      presetsRefreshPending = true
      return false
    }
    presetsLoading.value = true
    presetsError.value = ''
    try {
      const payload = await fetchMediaPresets({ refresh })
      presets.value = Array.isArray(payload?.presets) ? payload.presets : []
      capabilities.value = normalizeCapabilities(payload?.capabilities)
      gpuProfiles.value = Array.isArray(payload?.gpu_profiles) ? payload.gpu_profiles : []
      presetsReady.value = payload?.ready === true
      presetsLoaded.value = true
      return true
    } catch (error) {
      presetsError.value = mediaErrorMessage(
        error,
        'Media presets and capabilities could not be loaded. Check the connection and retry.',
      )
      return false
    } finally {
      presetsLoading.value = false
      if (presetsRefreshPending) {
        presetsRefreshPending = false
        loadPresets()
      }
    }
  }

  async function loadCompletedJobs() {
    if (jobsLoading.value) {
      galleryRefreshPending = true
      return false
    }
    jobsLoading.value = true
    jobsError.value = ''
    try {
      const page = normalizeMediaJobList(
        await fetchMediaJobs({
          status: 'completed',
          limit: GALLERY_PAGE_SIZE,
          offset: 0,
        }),
      )
      jobs.value = page.items
      jobsTotal.value = page.total
      jobsLimit.value = page.limit
      jobsLoaded.value = true
      return true
    } catch (error) {
      jobsError.value = mediaErrorMessage(
        error,
        'Completed media jobs could not be loaded. Retry to refresh the gallery.',
      )
      return false
    } finally {
      jobsLoading.value = false
      if (galleryRefreshPending) {
        galleryRefreshPending = false
        loadCompletedJobs()
      }
    }
  }

  async function loadMoreJobs() {
    if (jobsLoading.value || jobsLoadingMore.value) return false
    if (!jobsLoaded.value || jobs.value.length >= jobsTotal.value) return false
    jobsLoadingMore.value = true
    jobsError.value = ''
    try {
      const offset = jobs.value.length
      const page = normalizeMediaJobList(
        await fetchMediaJobs({
          status: 'completed',
          limit: GALLERY_PAGE_SIZE,
          offset,
        }),
      )
      const known = new Set(jobs.value.map((job) => job.id))
      const appended = page.items.filter((job) => !known.has(job.id))
      jobs.value = jobs.value.concat(appended)
      jobsTotal.value = Math.max(page.total, jobs.value.length)
      jobsLimit.value = page.limit
      return true
    } catch (error) {
      jobsError.value = mediaErrorMessage(
        error,
        'More completed media jobs could not be loaded. Retry to continue.',
      )
      return false
    } finally {
      jobsLoadingMore.value = false
    }
  }

  /**
   * Pick the newest non-terminal job from `GET /api/media/jobs` and reconnect
   * its SSE stream. Used on mount/reload and after returning to the workspace.
   */
  async function restoreActiveJob() {
    activeLookupError.value = ''
    activeLookupLoading.value = true
    try {
      const page = normalizeMediaJobList(await fetchMediaJobs({ limit: ACTIVE_SCAN_LIMIT }))
      const active = page.items.find((job) => isActiveMediaStatus(job.status)) || null
      if (active) {
        const alreadyConnected =
          activeJob.value?.id === active.id && eventSource !== null && !done.value
        if (!alreadyConnected) connectToJob(active)
        return active
      }
      if (activeJob.value && isActiveMediaStatus(activeJob.value.status)) {
        const settled = page.items.find((job) => job.id === activeJob.value.id)
        if (settled) {
          finishJob(settled)
        } else {
          disposeEvents({ clearState: true })
          trackedJobId = ''
          completedJobId = ''
          activeJob.value = null
          progress.value = null
          logs.value = []
          done.value = false
        }
      }
      return null
    } catch (error) {
      activeLookupError.value = mediaErrorMessage(
        error,
        'Could not check for an active media job. Retry to reconnect.',
      )
      return null
    } finally {
      activeLookupLoading.value = false
    }
  }

  async function submitJob(payload) {
    if (submitting.value) return null
    submitting.value = true
    submitError.value = ''
    try {
      const response = await createMediaJob(payload)
      const raw = asObject(response)?.job && !asObject(response)?.id ? response.job : response
      const created = normalizeMediaJob(raw)
      if (!created?.id) throw new Error('The media job response did not include a job id.')
      connectToJob(created)
      return created
    } catch (error) {
      submitError.value = mediaErrorMessage(
        error,
        'The media job could not be started. Check the settings and try again.',
      )
      return null
    } finally {
      submitting.value = false
    }
  }

  async function cancelActiveJob() {
    const job = activeJob.value
    if (!job?.id || cancelling.value) return null
    cancelling.value = true
    cancelError.value = ''
    try {
      const response = await cancelMediaJob(job.id)
      const raw = asObject(response)?.job && !asObject(response)?.id ? response.job : response
      const updated = raw && typeof raw === 'object' ? mergeJob(activeJob.value, raw) : null
      if (updated) {
        activeJob.value = updated
        if (updated.progress) progress.value = normalizeMediaProgress(updated.progress)
        if (isTerminalMediaStatus(updated.status)) finishJob(updated)
      }
      return updated || activeJob.value
    } catch (error) {
      cancelError.value = mediaErrorMessage(
        error,
        'The job could not be cancelled. It may have already finished; refresh the run to check.',
      )
      return null
    } finally {
      cancelling.value = false
    }
  }

  async function deleteJob(jobId) {
    if (!jobId || deletingJobId.value) return false
    deletingJobId.value = jobId
    deleteError.value = ''
    try {
      await deleteMediaJob(jobId)
      jobs.value = jobs.value.filter((job) => job.id !== jobId)
      jobsTotal.value = Math.max(0, jobsTotal.value - 1)
      if (activeJob.value?.id === jobId && isTerminalMediaStatus(activeJob.value.status)) {
        activeJob.value = null
        progress.value = null
        logs.value = []
        done.value = false
        finishedJob.value = null
        completedJobId = ''
      }
      return true
    } catch (error) {
      deleteError.value = mediaErrorMessage(
        error,
        'The completed job could not be deleted. Refresh the gallery and try again.',
      )
      return false
    } finally {
      deletingJobId.value = ''
    }
  }

  async function uploadAsset(file) {
    uploadingAssets.value += 1
    try {
      const raw = await uploadMediaAsset(file)
      const assetId = String(raw?.asset_id ?? raw?.id ?? '').trim()
      if (!assetId) throw new Error('The upload response did not include an asset id.')
      return {
        ...raw,
        asset_id: assetId,
        url: raw?.url || mediaAssetUrl(assetId),
        filename: raw?.filename || file?.name || assetId,
      }
    } finally {
      uploadingAssets.value = Math.max(0, uploadingAssets.value - 1)
    }
  }

  function clearPresetsError() {
    presetsError.value = ''
  }
  function clearSubmitError() {
    submitError.value = ''
  }
  function clearCancelError() {
    cancelError.value = ''
  }
  function clearGalleryError() {
    jobsError.value = ''
  }
  function clearDeleteError() {
    deleteError.value = ''
  }
  function clearActiveLookupError() {
    activeLookupError.value = ''
  }

  return {
    // state
    presets,
    capabilities,
    gpuProfiles,
    presetsReady,
    presetsLoaded,
    presetsLoading,
    presetsError,
    jobs,
    jobsTotal,
    jobsLimit,
    jobsLoaded,
    jobsLoading,
    jobsLoadingMore,
    jobsError,
    activeJob,
    progress,
    logs,
    done,
    connectionState,
    connectionError,
    activeLookupLoading,
    activeLookupError,
    finishedJob,
    submitting,
    submitError,
    cancelling,
    cancelError,
    deletingJobId,
    deleteError,
    uploadingAssets,
    uploading,
    // actions
    loadPresets,
    loadCompletedJobs,
    loadMoreJobs,
    restoreActiveJob,
    submitJob,
    cancelActiveJob,
    deleteJob,
    uploadAsset,
    reconnectActiveJob,
    retryLiveUpdates,
    closeEvents,
    clearPresetsError,
    clearSubmitError,
    clearCancelError,
    clearGalleryError,
    clearDeleteError,
    clearActiveLookupError,
    // helpers exposed for views/tests
    jobKindLabel(job) {
      const preset = presets.value.find((item) => item.id === job?.preset_id) || null
      return mediaKindLabel(preset, job)
    },
  }
})
