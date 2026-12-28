/**
 * Pure presentation helpers for media jobs: statuses, stages, timings and
 * metadata badges. All labels that describe a kind or parameter come from the
 * API payload; only generic UI state labels live here.
 */
import { mediaArtifactUrl, mediaJobEventsUrl } from '@/api/media'
import { humanizeMediaKey } from './mediaParams'

export const MEDIA_TERMINAL_STATUSES = ['completed', 'failed', 'cancelled']

const STATUS_LABELS = {
  queued: 'Queued',
  evicting_gpus: 'Evicting resident models',
  running: 'Running',
  postprocessing: 'Postprocessing',
  completed: 'Completed',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

const STATUS_SEVERITIES = {
  queued: 'info',
  evicting_gpus: 'warn',
  running: 'info',
  postprocessing: 'info',
  completed: 'success',
  failed: 'danger',
  cancelled: 'secondary',
}

const VIDEO_EXTENSIONS = ['mp4', 'webm', 'mov', 'mkv', 'avi', 'm4v']
const IMAGE_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'gif', 'avif', 'bmp']

export function isTerminalMediaStatus(status) {
  return MEDIA_TERMINAL_STATUSES.includes(String(status ?? ''))
}

/** Any non-terminal, non-empty job phase (queued included) is followed live. */
export function isActiveMediaStatus(status) {
  const text = String(status ?? '')
  return text !== '' && !isTerminalMediaStatus(text)
}

export function mediaStatusLabel(status) {
  const key = String(status ?? '')
  return STATUS_LABELS[key] || humanizeMediaKey(key) || 'Media job'
}

export function mediaStatusSeverity(status) {
  return STATUS_SEVERITIES[String(status ?? '')] || 'secondary'
}

/** Normalize `preset.stages` (list of `{id,label}` or a keyed map) to a map. */
export function normalizeMediaStages(stages) {
  const labels = {}
  if (Array.isArray(stages)) {
    for (const stage of stages) {
      if (!stage) continue
      if (typeof stage === 'string') {
        labels[stage] = humanizeMediaKey(stage)
        continue
      }
      const id = String(stage.id ?? stage.key ?? stage.name ?? '').trim()
      if (!id) continue
      labels[id] = String(stage.label ?? '').trim() || humanizeMediaKey(id)
    }
    return labels
  }
  if (stages && typeof stages === 'object') {
    for (const [id, label] of Object.entries(stages)) {
      labels[id] = String(label ?? '').trim() || humanizeMediaKey(id)
    }
  }
  return labels
}

/** Stage pill label: preset `stages` label first, then API stage_label, then humanized. */
export function mediaStageLabel(preset, progress) {
  const stage = String(progress?.stage ?? '').trim()
  if (!stage) return ''
  const labels = normalizeMediaStages(preset?.stages)
  return labels[stage] || String(progress?.stage_label ?? '').trim() || humanizeMediaKey(stage)
}

export function mediaKindLabel(preset, job) {
  return (
    String(preset?.kind_label ?? '').trim() ||
    humanizeMediaKey(job?.kind ?? preset?.kind ?? '') ||
    'Media'
  )
}

export function findPresetForJob(presets, job) {
  if (!job || !Array.isArray(presets)) return null
  return presets.find((preset) => preset.id === job.preset_id) || null
}

export function promptForJob(job) {
  const params = job?.params && typeof job.params === 'object' ? job.params : null
  if (params && typeof params.prompt === 'string') return params.prompt
  if (typeof job?.prompt === 'string') return job.prompt
  if (typeof job?.params_json === 'string') {
    try {
      const parsed = JSON.parse(job.params_json)
      if (parsed && typeof parsed.prompt === 'string') return parsed.prompt
    } catch {
      // Untrusted persisted JSON: an unreadable prompt simply has no caption.
    }
  }
  return ''
}

export function refAssetIdsForJob(job) {
  const params = job?.params && typeof job.params === 'object' ? job.params : null
  const ids = params?.ref_asset_ids
  if (!Array.isArray(ids)) return []
  return ids.filter((id) => typeof id === 'string' && id.trim() !== '')
}

function parseTimestamp(value) {
  if (value === null || value === undefined || value === '') return null
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null
    return value > 100_000_000_000 ? value : value * 1000
  }
  const parsed = Date.parse(String(value))
  return Number.isFinite(parsed) ? parsed : null
}

function firstNumeric(...values) {
  for (const value of values) {
    if (value === null || value === undefined || value === '') continue
    const parsed = Number(value)
    if (Number.isFinite(parsed)) return parsed
  }
  return null
}

function metaStreams(meta) {
  return Array.isArray(meta?.streams)
    ? meta.streams.filter((item) => item && typeof item === 'object')
    : []
}

function firstStream(meta, kind) {
  return metaStreams(meta).find((stream) => String(stream.codec_type ?? '') === kind) || null
}

export function mediaDimensions(job) {
  const meta = job?.media_meta && typeof job.media_meta === 'object' ? job.media_meta : {}
  const videoStream = firstStream(meta, 'video')
  const width = firstNumeric(
    meta.width,
    meta.video?.width,
    meta.dimensions?.width,
    meta.image?.width,
    videoStream?.width,
  )
  const height = firstNumeric(
    meta.height,
    meta.video?.height,
    meta.dimensions?.height,
    meta.image?.height,
    videoStream?.height,
  )
  if (width === null || height === null || width <= 0 || height <= 0) return null
  return { width: Math.round(width), height: Math.round(height) }
}

export function mediaDurationSeconds(job) {
  const meta = job?.media_meta && typeof job.media_meta === 'object' ? job.media_meta : {}
  const videoStream = firstStream(meta, 'video')
  return firstNumeric(
    meta.duration,
    meta.duration_s,
    meta.duration_seconds,
    meta.format?.duration,
    meta.video?.duration,
    videoStream?.duration,
  )
}

export function mediaAudioSampleRate(job) {
  const meta = job?.media_meta && typeof job.media_meta === 'object' ? job.media_meta : {}
  const audioStream = firstStream(meta, 'audio')
  return firstNumeric(
    meta.audio_sample_rate,
    meta.audioSampleRate,
    meta.sample_rate,
    meta.sampleRate,
    meta.sample_rate_hz,
    meta.audio?.sample_rate,
    meta.audio?.sampleRate,
    audioStream?.sample_rate,
  )
}

/** Wall-clock run duration in seconds (timings/meta first, then timestamps). */
export function wallTimeSeconds(job) {
  const meta = job?.media_meta && typeof job.media_meta === 'object' ? job.media_meta : {}
  const timings = meta.timings && typeof meta.timings === 'object' ? meta.timings : {}
  const direct = firstNumeric(
    meta.wall_time_s,
    meta.wall_seconds,
    meta.wall_time,
    timings.wall_s,
    timings.wall_seconds,
    timings.wall_time_s,
    timings.wall_time,
    job?.wall_time_s,
    job?.wall_seconds,
    job?.timings?.wall_s,
    job?.timings?.wall_seconds,
    job?.progress?.elapsed_s,
  )
  if (direct !== null && direct > 0) return direct
  const millis = firstNumeric(meta.wall_ms, meta.wall_time_ms, timings.wall_ms, job?.wall_ms)
  if (millis !== null && millis > 0) return millis / 1000
  const start = parseTimestamp(job?.started_at ?? job?.created_at)
  const end = parseTimestamp(job?.finished_at)
  if (start !== null && end !== null && end >= start) return (end - start) / 1000
  return null
}

/** Seconds elapsed for the active card timer (start -> now, or -> finished_at). */
export function elapsedSecondsForJob(job, now = Date.now()) {
  const start = parseTimestamp(job?.started_at ?? job?.created_at)
  if (start === null) return null
  const terminal = isTerminalMediaStatus(job?.status)
  const end = terminal ? (parseTimestamp(job?.finished_at) ?? now) : now
  return Math.max(0, (end - start) / 1000)
}

export function formatElapsedSeconds(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0))
  const minutes = Math.floor(total / 60)
  const rest = total % 60
  if (minutes > 0) return `${minutes}m ${String(rest).padStart(2, '0')}s`
  return `${rest}s`
}

export function formatMediaSeconds(value, digits = 2) {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) return ''
  const fixed = parsed.toFixed(Math.max(0, digits))
  const trimmed = fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed
  return `${trimmed}s`
}

export function formatMediaSampleRate(hz) {
  const parsed = Number(hz)
  if (!Number.isFinite(parsed) || parsed <= 0) return ''
  const khz = Number((parsed / 1000).toFixed(3))
  return `${khz}kHz`
}

/**
 * Decide whether a completed artifact is a video or an image. The preset's
 * API-declared output kind wins; mime, artifact extension and kind are
 * fallbacks for payloads that omit it.
 */
export function mediaKindForJob(job, preset = null) {
  const declared = String(preset?.output?.media_kind ?? '')
    .trim()
    .toLowerCase()
  if (declared === 'video' || declared === 'image') return declared
  const meta = job?.media_meta && typeof job.media_meta === 'object' ? job.media_meta : {}
  const mime = String(
    meta.mime_type ?? meta.media_type ?? preset?.output?.mime_type ?? '',
  ).toLowerCase()
  if (mime.startsWith('video/')) return 'video'
  if (mime.startsWith('image/')) return 'image'
  const kind = String(job?.kind ?? preset?.kind ?? '').toLowerCase()
  if (kind.includes('video')) return 'video'
  if (kind.includes('image')) return 'image'
  const extension = artifactExtension(job, preset)
  if (VIDEO_EXTENSIONS.includes(extension)) return 'video'
  if (IMAGE_EXTENSIONS.includes(extension)) return 'image'
  return 'image'
}

function artifactExtension(job, preset = null) {
  const candidates = [job?.artifact_path, job?.artifact_url, preset?.output?.artifact]
  for (const candidate of candidates) {
    const text = String(candidate ?? '').split('?')[0]
    const match = /\.([a-z0-9]+)$/i.exec(text)
    if (match) return match[1].toLowerCase()
  }
  const mime = String(job?.media_meta?.mime_type ?? preset?.output?.mime_type ?? '')
  if (mime === 'video/mp4') return 'mp4'
  if (mime === 'video/webm') return 'webm'
  if (mime === 'image/png') return 'png'
  if (mime === 'image/jpeg') return 'jpg'
  if (mime === 'image/webp') return 'webp'
  const kind = String(job?.kind ?? preset?.kind ?? '').toLowerCase()
  if (kind.includes('video')) return 'mp4'
  if (kind.includes('image')) return 'png'
  return ''
}

export function artifactUrlForJob(job) {
  if (!job) return ''
  return job.artifact_url || (job.id ? mediaArtifactUrl(job.id) : '')
}

export function eventsUrlForJob(job) {
  if (!job) return ''
  return job.events_url || (job.id ? mediaJobEventsUrl(job.id) : '')
}

function baseName(path) {
  const text = String(path ?? '')
    .split('?')[0]
    .replace(/\\/g, '/')
  return text.slice(text.lastIndexOf('/') + 1)
}

export function downloadFilenameForJob(job, preset = null) {
  const fromPath = baseName(job?.artifact_path)
  if (fromPath) return fromPath
  const fromPreset = baseName(preset?.output?.artifact)
  if (fromPreset) return fromPreset
  // The artifact URL ends in the job id, not a file name; only use it when it
  // carries a real extension.
  const fromUrl = baseName(job?.artifact_url)
  if (fromUrl && /\.[a-z0-9]+$/i.test(fromUrl)) return fromUrl
  const extension = artifactExtension(job, preset)
  const stem = String(preset?.id || job?.kind || 'media') + '-' + String(job?.id ?? '').slice(0, 8)
  return extension ? `${stem}.${extension}` : stem
}

/** Badge labels from media metadata and timings, in display order. */
export function mediaBadgesForJob(job, { preset = null, gpuProfiles = [] } = {}) {
  const badges = []
  const duration = mediaDurationSeconds(job)
  if (duration !== null && duration > 0) {
    badges.push({ key: 'duration', label: formatMediaSeconds(duration, 2) })
  }
  const sampleRate = mediaAudioSampleRate(job)
  if (sampleRate !== null && sampleRate > 0) {
    badges.push({ key: 'sample_rate', label: formatMediaSampleRate(sampleRate) })
  }
  const dimensions = mediaDimensions(job)
  if (mediaKindForJob(job, preset) !== 'video' && dimensions) {
    badges.push({ key: 'dimensions', label: `${dimensions.width}×${dimensions.height}` })
  }
  const gpuLabel = gpuProfileLabelForJob(job, gpuProfiles)
  if (gpuLabel) badges.push({ key: 'gpu', label: gpuLabel })
  const wall = wallTimeSeconds(job)
  if (wall !== null && wall > 0) {
    badges.push({ key: 'wall', label: formatMediaSeconds(wall, 1) })
  }
  return badges
}

export function gpuProfileLabelForJob(job, gpuProfiles = []) {
  if (job?.gpu_profile_label) return String(job.gpu_profile_label)
  const match = (Array.isArray(gpuProfiles) ? gpuProfiles : []).find(
    (profile) =>
      profile?.id === job?.gpu_profile &&
      (!profile.engine_id || !job?.engine_id || profile.engine_id === job.engine_id),
  )
  return match?.label || String(job?.gpu_profile ?? '')
}

export function allowedGpuProfilesForPreset(preset, gpuProfiles) {
  const profiles = Array.isArray(gpuProfiles) ? gpuProfiles : []
  const allowed = Array.isArray(preset?.allowed_gpu_profiles) ? preset.allowed_gpu_profiles : []
  return allowed
    .map(
      (id) =>
        profiles.find(
          (profile) =>
            profile?.id === id &&
            (!profile.engine_id || !preset?.engine_id || profile.engine_id === preset.engine_id),
        ) || profiles.find((profile) => profile?.id === id),
    )
    .filter(Boolean)
}

export function evictionLabels(evicts) {
  if (!Array.isArray(evicts)) return []
  return evicts
    .map((item) => {
      if (typeof item === 'string') return item.trim()
      if (item && typeof item === 'object') {
        return String(item.label ?? item.model_id ?? item.model ?? item.id ?? '').trim()
      }
      return ''
    })
    .filter(Boolean)
}

/** Live eviction/lease badge for the selected GPU profile. */
export function gpuProfileBadge(profile) {
  if (!profile) return null
  const evicts = evictionLabels(profile.evicts)
  const leased = profile.leased === true
  const names = evicts.join(', ')
  if (leased && evicts.length) {
    return {
      label: `GPUs leased · evicts ${evicts.length}`,
      severity: 'warn',
      detail: `Another run holds these GPUs. Loaded models may be evicted when this job starts: ${names}.`,
    }
  }
  if (leased) {
    return {
      label: 'GPUs leased',
      severity: 'warn',
      detail: 'Another run holds these GPUs; this job waits for the lease.',
    }
  }
  if (evicts.length) {
    return {
      label: `Evicts ${evicts.length} loaded ${evicts.length === 1 ? 'model' : 'models'}`,
      severity: 'warn',
      detail: `Starting this job evicts: ${names}.`,
    }
  }
  return {
    label: 'GPUs available',
    severity: 'success',
    detail: 'No loaded models will be evicted.',
  }
}
