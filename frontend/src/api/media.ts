/**
 * Typed contracts and API calls for the engine-neutral Media workspace.
 *
 * Everything the composer offers is described by `GET /api/media/presets`:
 * kinds, presets, GPU profiles, parameter specs, prompt/reference limits,
 * stage labels and output media kinds. No engine identity is encoded here.
 */
import axios from '@/api/client.js'

export type MediaParamType = 'enum' | 'integer' | 'number' | 'boolean' | 'string'
export type MediaParamScalar = string | number | boolean
export type MediaParamValue = MediaParamScalar | null

export interface MediaParamChoice {
  value: MediaParamScalar
  label?: string
}

/** One manifest-declared tunable presented by the composer. */
export interface MediaParamSpec {
  key: string
  label: string
  type: MediaParamType
  default?: MediaParamValue
  choices?: Array<MediaParamScalar | MediaParamChoice>
  min?: number | null
  max?: number | null
  step?: number | null
  description?: string
  placeholder?: string
  unit?: string | null
}

export interface MediaPromptSpec {
  label: string
  required: boolean
  max_length: number
  placeholder?: string
}

export type MediaOutputMode = 'file' | 'directory'
export type MediaOutputKind = 'video' | 'image'

export interface MediaOutputSpec {
  mode: MediaOutputMode
  artifact: string
  mime_type: string
  media_kind: MediaOutputKind
  pattern?: string | null
}

export interface MediaStage {
  id: string
  label: string
}

export interface MediaPreset {
  id: string
  label: string
  description: string
  kind: string
  kind_label: string
  engine_id: string
  engine_label: string
  subcommand: string[]
  defaults: Record<string, MediaParamValue>
  params: MediaParamSpec[]
  allowed_gpu_profiles: string[]
  max_reference_images: number
  prompt: MediaPromptSpec
  output: MediaOutputSpec
  stages: MediaStage[]
}

export type MediaCheckStatus = 'ok' | 'failed' | 'skipped'

export interface MediaCapabilityCheck {
  id: string
  label: string
  status: MediaCheckStatus
  detail: string
}

/** Cached readiness result for one engine's one-shot job support. */
export interface MediaCapabilities {
  engine_id: string
  engine_label: string
  ready: boolean
  probed_at: string | number | null
  checks: MediaCapabilityCheck[]
  binary_path?: string | null
  timeout?: number | null
}

export interface MediaGpuProfile {
  id: string
  label: string
  engine_id: string
  devices: number[]
  flags: string[]
  safety_floor_mib: number
  evicts: string[]
  leased: boolean
}

export interface MediaPresetsResponse {
  ready: boolean
  capabilities: MediaCapabilities[]
  presets: MediaPreset[]
  gpu_profiles: MediaGpuProfile[]
}

export interface MediaAssetResponse {
  asset_id: string
  url: string
  sha256: string
  mime_type: string
  size: number
  filename: string
}

/** Alias used by composer state that only needs the asset identity and URL. */
export type MediaAsset = MediaAssetResponse

export type MediaJobStatus =
  'queued' | 'evicting_gpus' | 'running' | 'postprocessing' | 'completed' | 'failed' | 'cancelled'

export interface MediaProgress {
  stage: string
  step: number | null
  total_steps: number | null
  elapsed_s: number
  message: string | null
}

/**
 * Persisted job params: the prompt, reference asset IDs, and every resolved
 * manifest parameter flattened beside them. Dynamic keys are manifest data.
 */
export interface MediaJobParams {
  prompt?: string
  ref_asset_ids?: string[]
  [key: string]: unknown
}

/** Parsed `media_meta` from artifact postprocessing; keys are engine data. */
export interface MediaMetadata {
  duration?: number | string | null
  audio_sample_rate?: number | null
  width?: number | null
  height?: number | null
  wall_time_s?: number | null
  [key: string]: unknown
}

export interface MediaJob {
  id: string
  kind: string
  status: MediaJobStatus
  preset_id: string
  engine_id: string
  gpu_profile: string
  gpu_profile_label: string | null
  params_json: string
  params: MediaJobParams
  progress_json: string | null
  progress: MediaProgress
  pid: number | null
  pgid: number | null
  artifact_path: string | null
  artifact_url: string | null
  media_meta_json: string | null
  media_meta: MediaMetadata | null
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  events_url: string
}

export interface MediaJobListResponse {
  items: MediaJob[]
  total: number
  limit: number
  offset: number
}

export interface MediaJobQuery {
  kind?: string
  status?: MediaJobStatus | string
  limit?: number
  offset?: number
}

export interface MediaCreateJobPayload {
  preset_id: string
  gpu_profile: string
  prompt: string
  ref_asset_ids: string[]
  params: Record<string, MediaParamValue>
}

/** One replay/live log line published by the event hub. */
export interface MediaLogLine {
  seq?: number
  line: string
  ts?: string | number
}

/**
 * Initial SSE `snapshot`. The docs contract carries `{job, progress, logs,
 * done}`; the event hub additionally exposes `terminal` and `status`.
 * `done` may be a boolean or the terminal job payload.
 */
export interface MediaSnapshotEvent {
  job?: MediaJob
  progress?: Partial<MediaProgress> | Record<string, never>
  logs?: Array<MediaLogLine | string>
  done?: boolean | MediaJob | null
  terminal?: boolean
  status?: string | null
}

export interface MediaLogEvent extends MediaLogLine {
  stream?: string
}

export interface MediaStatusEvent {
  status: MediaJobStatus | string
  job?: MediaJob
  progress?: Partial<MediaProgress>
  error?: string | null
}

export async function fetchMediaPresets(
  options: { refresh?: boolean } = {},
): Promise<MediaPresetsResponse> {
  const { data } = await axios.get<MediaPresetsResponse>('/api/media/presets', {
    params: options.refresh ? { refresh: true } : undefined,
  })
  return data
}

export async function uploadMediaAsset(file: File): Promise<MediaAssetResponse> {
  const form = new FormData()
  form.append('file', file)
  const { data } = await axios.post<MediaAssetResponse>('/api/media/assets', form)
  return data
}

export async function createMediaJob(payload: MediaCreateJobPayload): Promise<MediaJob> {
  const { data } = await axios.post<MediaJob>('/api/media/jobs', payload)
  return data
}

export async function fetchMediaJobs(query: MediaJobQuery = {}): Promise<MediaJobListResponse> {
  const params: Record<string, string | number> = {}
  if (query.kind) params.kind = query.kind
  if (query.status) params.status = query.status
  if (query.limit != null) params.limit = query.limit
  if (query.offset != null) params.offset = query.offset
  const { data } = await axios.get<MediaJobListResponse>('/api/media/jobs', {
    params: Object.keys(params).length ? params : undefined,
  })
  return data
}

export async function fetchMediaJob(id: string): Promise<MediaJob> {
  const { data } = await axios.get<MediaJob>(`/api/media/jobs/${encodeURIComponent(id)}`)
  return data
}

export async function cancelMediaJob(id: string): Promise<MediaJob> {
  const { data } = await axios.post<MediaJob>(`/api/media/jobs/${encodeURIComponent(id)}/cancel`)
  return data
}

export async function deleteMediaJob(id: string): Promise<void> {
  await axios.delete(`/api/media/jobs/${encodeURIComponent(id)}`)
}

export function mediaArtifactUrl(id: string): string {
  return `/api/media/artifacts/${encodeURIComponent(id)}`
}

export function mediaAssetUrl(assetId: string): string {
  return `/api/media/assets/${encodeURIComponent(assetId)}`
}

export function mediaJobEventsUrl(id: string): string {
  return `/api/media/jobs/${encodeURIComponent(id)}/events`
}

// ---------------------------------------------------------------------------
// Persisted audio results (audio gallery)
// ---------------------------------------------------------------------------

/**
 * One saved audio output. `task`, `task_label`, `model_id`, `model_label` and
 * `input` are opaque request metadata from whatever audio surface produced the
 * clip; the gallery renders them without knowing an engine.
 */
export interface AudioResultItem {
  id: string
  kind: string
  label: string | null
  filename: string
  mime_type: string
  size: number
  duration_s: number | null
  model_id: string | null
  model_label: string | null
  task: string | null
  task_label: string | null
  prompt: string | null
  input: Record<string, unknown> | null
  sample_rate: number | null
  channels: number | null
  created_at: string
  url: string
}

export interface AudioResultListResponse {
  items: AudioResultItem[]
  total: number
  limit: number
  offset: number
}

export interface AudioResultQuery {
  limit?: number
  offset?: number
}

/** One clip plus the request context captured when the audio task finished. */
export interface AudioResultUpload {
  blob: Blob
  filename?: string | null
  label?: string | null
  model_id?: string | null
  model_label?: string | null
  task?: string | null
  task_label?: string | null
  prompt?: string | null
  input?: Record<string, unknown> | null
  sample_rate?: number | null
  channels?: number | null
}

function appendOptionalFormValue(
  form: FormData,
  key: string,
  value: string | number | null | undefined,
): void {
  if (value === null || value === undefined) return
  const text = String(value)
  if (!text.trim()) return
  form.append(key, text)
}

/** Build the multipart body for `POST /api/media/audio-results`. */
export function buildAudioResultForm(payload: AudioResultUpload): FormData {
  const form = new FormData()
  const filename = String(payload.filename || 'audio.wav')
  // Give the multipart part a real File name; some DOM implementations ignore
  // the third argument of FormData.append and would upload a generic "blob".
  let upload: Blob = payload.blob
  if (typeof File === 'function') {
    const declaredName =
      typeof (payload.blob as { name?: unknown }).name === 'string'
        ? String((payload.blob as { name?: string }).name)
        : ''
    if (declaredName !== filename) {
      upload = new File([payload.blob], filename, { type: payload.blob.type || 'audio/wav' })
    }
  }
  form.append('file', upload, filename)
  appendOptionalFormValue(form, 'filename', filename)
  appendOptionalFormValue(form, 'label', payload.label)
  appendOptionalFormValue(form, 'model_id', payload.model_id)
  appendOptionalFormValue(form, 'model_label', payload.model_label)
  appendOptionalFormValue(form, 'task', payload.task)
  appendOptionalFormValue(form, 'task_label', payload.task_label)
  appendOptionalFormValue(form, 'prompt', payload.prompt)
  appendOptionalFormValue(form, 'sample_rate', payload.sample_rate)
  appendOptionalFormValue(form, 'channels', payload.channels)
  const input = payload.input
  if (input && typeof input === 'object' && !Array.isArray(input) && Object.keys(input).length) {
    form.append('input_json', JSON.stringify(input))
  }
  return form
}

export async function uploadAudioResult(payload: AudioResultUpload): Promise<AudioResultItem> {
  const { data } = await axios.post<AudioResultItem>(
    '/api/media/audio-results',
    buildAudioResultForm(payload),
  )
  return data
}

export async function fetchAudioResults(
  query: AudioResultQuery = {},
): Promise<AudioResultListResponse> {
  const params: Record<string, string | number> = {}
  if (query.limit != null) params.limit = query.limit
  if (query.offset != null) params.offset = query.offset
  const { data } = await axios.get<AudioResultListResponse>('/api/media/audio-results', {
    params: Object.keys(params).length ? params : undefined,
  })
  return data
}

export async function deleteAudioResult(id: string): Promise<void> {
  await axios.delete(`/api/media/audio-results/${encodeURIComponent(id)}`)
}

/** Playback and download URL for a persisted audio result. */
export function audioResultUrl(id: string): string {
  return `/api/media/audio-results/${encodeURIComponent(id)}/audio`
}
