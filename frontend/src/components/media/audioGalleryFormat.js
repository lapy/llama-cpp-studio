/**
 * Pure presentation helpers for persisted audio results. Task and model names
 * are opaque strings from the API payload; only generic UI state lives here.
 */
import { formatBytes } from '@/utils/formatting'
import { formatMediaSampleRate } from './mediaFormat'
import { humanizeMediaKey } from './mediaParams'

/** Request fields that commonly carry the human prompt of an audio task. */
export const AUDIO_PROMPT_INPUT_FIELDS = ['prompt', 'text', 'input', 'description', 'lyrics']

function textOrNull(value) {
  if (typeof value !== 'string') return null
  const text = value.trim()
  return text ? text : null
}

/**
 * Derive a caption from the generic request envelope. Only prompt-like string
 * fields are considered; the rest of the input stays opaque.
 */
export function audioResultPrompt(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null
  for (const key of AUDIO_PROMPT_INPUT_FIELDS) {
    const value = input[key]
    if (typeof value === 'string' && value.trim()) return value.trim()
  }
  return null
}

export function audioResultTitle(item) {
  return (
    textOrNull(item?.label) ||
    textOrNull(item?.task_label) ||
    textOrNull(item?.task) ||
    'Audio result'
  )
}

function audioInputSummary(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return ''
  const parts = []
  for (const [key, value] of Object.entries(input)) {
    if (parts.length >= 3) break
    if (AUDIO_PROMPT_INPUT_FIELDS.includes(key)) continue
    let text = ''
    if (typeof value === 'string') text = value.trim()
    else if (typeof value === 'number' || typeof value === 'boolean') text = String(value)
    else if (Array.isArray(value)) {
      const flat = value
        .filter((entry) => typeof entry === 'string' || typeof entry === 'number')
        .map((entry) => String(entry).trim())
        .filter(Boolean)
      if (flat.length) text = flat.join(', ')
    }
    if (!text) continue
    if (text.length > 60) text = `${text.slice(0, 57)}…`
    parts.push(`${humanizeMediaKey(key)}: ${text}`)
  }
  return parts.join(' · ')
}

/** Prompt when persisted, else a compact summary of other request fields. */
export function audioResultSummary(item) {
  return (
    textOrNull(item?.prompt) || audioResultPrompt(item?.input) || audioInputSummary(item?.input)
  )
}

export function formatAudioDuration(value) {
  const total = Number(value)
  if (!Number.isFinite(total) || total <= 0) return ''
  if (total < 60) {
    const digits = total < 10 ? 2 : 1
    const fixed = total.toFixed(digits).replace(/\.?0+$/, '')
    return `${fixed}s`
  }
  const rounded = Math.round(total)
  const hours = Math.floor(rounded / 3600)
  const minutes = Math.floor((rounded % 3600) / 60)
  const seconds = rounded % 60
  if (hours > 0) return `${hours}h ${minutes}m`
  return `${minutes}m ${String(seconds).padStart(2, '0')}s`
}

export function formatAudioChannels(value) {
  const channels = Number(value)
  if (!Number.isFinite(channels) || channels <= 0) return ''
  const count = Math.round(channels)
  if (count === 1) return 'mono'
  if (count === 2) return 'stereo'
  return `${count} channels`
}

export function formatAudioResultDate(value) {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''
  try {
    return new Intl.DateTimeFormat('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      timeZone: 'UTC',
    }).format(date)
  } catch {
    return String(value).slice(0, 10)
  }
}

export function audioResultDownloadName(item) {
  return textOrNull(item?.filename) || `audio-result-${String(item?.id || 'audio').slice(0, 8)}.wav`
}

/** Generic metadata badges in display order: task, model, duration, date, size. */
export function audioResultBadges(item) {
  const badges = []
  const task = textOrNull(item?.task_label) || textOrNull(item?.task)
  if (task) badges.push({ key: 'task', label: task })
  const model = textOrNull(item?.model_label) || textOrNull(item?.model_id)
  if (model) badges.push({ key: 'model', label: model })
  const duration = formatAudioDuration(item?.duration_s)
  if (duration) badges.push({ key: 'duration', label: duration })
  const sampleRate = formatMediaSampleRate(item?.sample_rate)
  if (sampleRate) badges.push({ key: 'sample_rate', label: sampleRate })
  const channels = formatAudioChannels(item?.channels)
  if (channels) badges.push({ key: 'channels', label: channels })
  const created = formatAudioResultDate(item?.created_at)
  if (created) badges.push({ key: 'created', label: created })
  const size = Number(item?.size)
  if (Number.isFinite(size) && size > 0) badges.push({ key: 'size', label: formatBytes(size) })
  return badges
}
