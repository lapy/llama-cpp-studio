import { describe, expect, it } from 'vitest'
import {
  allowedGpuProfilesForPreset,
  artifactUrlForJob,
  downloadFilenameForJob,
  elapsedSecondsForJob,
  evictionLabels,
  formatElapsedSeconds,
  formatMediaSampleRate,
  formatMediaSeconds,
  gpuProfileBadge,
  gpuProfileLabelForJob,
  isActiveMediaStatus,
  isTerminalMediaStatus,
  mediaAudioSampleRate,
  mediaBadgesForJob,
  mediaDimensions,
  mediaKindForJob,
  mediaStageLabel,
  mediaStatusLabel,
  normalizeMediaStages,
  promptForJob,
  wallTimeSeconds,
} from './mediaFormat'

const PRESET = {
  id: 'preset-a',
  kind: 'video',
  kind_label: 'Video',
  engine_id: 'engine-a',
  output: { media_kind: 'video', mime_type: 'video/mp4', artifact: 'output.mp4' },
  stages: [
    { id: 'loading', label: 'Loading model' },
    { id: 'render', label: 'Rendering' },
  ],
}

const PROFILE = { id: 'gpu-a', label: '4× Test GPU', engine_id: 'engine-a' }

describe('mediaFormat', () => {
  it('normalizes both stage list and stage map shapes, with humanized fallbacks', () => {
    expect(normalizeMediaStages(PRESET.stages)).toEqual({
      loading: 'Loading model',
      render: 'Rendering',
    })
    expect(normalizeMediaStages({ prepare: 'Preparing', decode_step: '' })).toEqual({
      prepare: 'Preparing',
      decode_step: 'Decode step',
    })
    expect(normalizeMediaStages([])).toEqual({})
    expect(mediaStageLabel(PRESET, { stage: 'render' })).toBe('Rendering')
    expect(mediaStageLabel(PRESET, { stage: 'unknown_stage' })).toBe('Unknown stage')
    expect(mediaStageLabel(PRESET, { stage: 'x', stage_label: 'API label' })).toBe('API label')
    expect(mediaStageLabel(PRESET, {})).toBe('')
  })

  it('maps job state to labels, severities, and active/terminal predicates', () => {
    expect(mediaStatusLabel('queued')).toBe('Queued')
    expect(mediaStatusLabel('evicting_gpus')).toBe('Evicting resident models')
    expect(mediaStatusLabel('custom_phase')).toBe('Custom phase')
    expect(isTerminalMediaStatus('completed')).toBe(true)
    expect(isTerminalMediaStatus('failed')).toBe(true)
    expect(isTerminalMediaStatus('cancelled')).toBe(true)
    expect(isTerminalMediaStatus('running')).toBe(false)
    expect(isActiveMediaStatus('queued')).toBe(true)
    expect(isActiveMediaStatus('postprocessing')).toBe(true)
    expect(isActiveMediaStatus('completed')).toBe(false)
    expect(isActiveMediaStatus('')).toBe(false)
  })

  it('extracts ffprobe-style metadata and formats badges without audio on images', () => {
    const job = {
      media_meta: {
        format: { duration: '6.2' },
        streams: [
          { codec_type: 'video', width: 640, height: 360 },
          { codec_type: 'audio', sample_rate: '44100' },
        ],
      },
      gpu_profile_label: '4× Test GPU',
      started_at: '2026-01-01T12:00:00.000Z',
      finished_at: '2026-01-01T12:00:09.500Z',
    }
    expect(mediaDimensions(job)).toEqual({ width: 640, height: 360 })
    expect(mediaAudioSampleRate(job)).toBe(44100)
    expect(mediaBadgesForJob(job, { preset: PRESET, gpuProfiles: [PROFILE] })).toEqual([
      { key: 'duration', label: '6.2s' },
      { key: 'sample_rate', label: '44.1kHz' },
      { key: 'gpu', label: '4× Test GPU' },
      { key: 'wall', label: '9.5s' },
    ])

    const image = {
      kind: 'image',
      media_meta: { width: 800, height: 600 },
      gpu_profile: 'gpu-a',
      gpu_profile_label: null,
      progress: { elapsed_s: 3.25 },
    }
    expect(mediaBadgesForJob(image, { gpuProfiles: [PROFILE] })).toEqual([
      { key: 'dimensions', label: '800×600' },
      { key: 'gpu', label: '4× Test GPU' },
      { key: 'wall', label: '3.3s' },
    ])
    expect(mediaBadgesForJob({ media_meta: null }, {})).toEqual([])
  })

  it('formats seconds/sample rates and falls back through wall-time sources', () => {
    expect(formatMediaSeconds(5.17, 2)).toBe('5.17s')
    expect(formatMediaSeconds(5, 2)).toBe('5s')
    expect(formatMediaSeconds(18.2, 1)).toBe('18.2s')
    expect(formatMediaSeconds(100, 0)).toBe('100s')
    expect(formatMediaSeconds(undefined)).toBe('')
    expect(formatMediaSampleRate(32000)).toBe('32kHz')
    expect(formatMediaSampleRate(44100)).toBe('44.1kHz')
    expect(formatMediaSampleRate(48000)).toBe('48kHz')
    expect(formatMediaSampleRate(0)).toBe('')

    expect(wallTimeSeconds({ media_meta: { wall_ms: 2500 } })).toBe(2.5)
    expect(
      wallTimeSeconds({
        started_at: '2026-01-01T12:00:00.000Z',
        finished_at: '2026-01-01T12:00:04.500Z',
      }),
    ).toBe(4.5)
    expect(
      elapsedSecondsForJob(
        { status: 'running', started_at: '2026-01-01T12:00:00.000Z' },
        Date.parse('2026-01-01T12:00:07.000Z'),
      ),
    ).toBe(7)
    expect(formatElapsedSeconds(65)).toBe('1m 05s')
    expect(formatElapsedSeconds(3.9)).toBe('3s')
  })

  it('prefers the API output media_kind and falls back through mime, kind, and extension', () => {
    expect(mediaKindForJob({ kind: 'anything' }, { output: { media_kind: 'video' } })).toBe('video')
    expect(mediaKindForJob({ kind: 'anything' }, { output: { media_kind: 'image' } })).toBe('image')
    expect(mediaKindForJob({ kind: 'clip', media_meta: { mime_type: 'video/webm' } })).toBe('video')
    expect(mediaKindForJob({ kind: 'clip', artifact_path: 'jobs/x/output.png' })).toBe('image')
    expect(mediaKindForJob({ kind: 'clip', artifact_path: 'jobs/x/output.mp4' })).toBe('video')
    expect(mediaKindForJob({ kind: 'video' })).toBe('video')
    expect(mediaKindForJob({ kind: 'image' })).toBe('image')
    expect(mediaKindForJob({ kind: 'unknown' })).toBe('image')
  })

  it('builds artifact download names and URL fallbacks', () => {
    expect(
      downloadFilenameForJob({ id: 'job-a', artifact_path: 'jobs/job-a/output.mp4' }, PRESET),
    ).toBe('output.mp4')
    expect(
      downloadFilenameForJob(
        { id: 'job-a', artifact_url: '/api/media/artifacts/job-a' },
        {
          output: { media_kind: 'image', mime_type: 'image/png', artifact: 'output.png' },
        },
      ),
    ).toBe('output.png')
    expect(downloadFilenameForJob({ id: 'abcdef123456', kind: 'video' })).toBe('video-abcdef12.mp4')
    expect(artifactUrlForJob({ id: 'job-a', artifact_url: null })).toBe(
      '/api/media/artifacts/job-a',
    )
    expect(artifactUrlForJob({ id: 'job-a', artifact_url: '/custom/artifact' })).toBe(
      '/custom/artifact',
    )
  })

  it('describes lease and eviction state for GPU profiles', () => {
    expect(gpuProfileBadge(null)).toBeNull()
    expect(gpuProfileBadge({ evicts: [], leased: false })).toMatchObject({
      label: 'GPUs available',
      severity: 'success',
    })
    expect(gpuProfileBadge({ evicts: ['model-a'], leased: false })).toMatchObject({
      label: 'Evicts 1 loaded model',
      severity: 'warn',
    })
    expect(gpuProfileBadge({ evicts: ['model-a', 'model-b'], leased: false })).toMatchObject({
      label: 'Evicts 2 loaded models',
      severity: 'warn',
    })
    expect(gpuProfileBadge({ evicts: [], leased: true })).toMatchObject({
      label: 'GPUs leased',
      severity: 'warn',
    })
    expect(gpuProfileBadge({ evicts: ['model-a'], leased: true })).toMatchObject({
      label: 'GPUs leased · evicts 1',
      severity: 'warn',
    })
    expect(evictionLabels([{ label: 'Friendly' }, { model_id: 'raw-id' }, 'name', null])).toEqual([
      'Friendly',
      'raw-id',
      'name',
    ])
  })

  it('limits GPU profiles to the preset allowance and resolves labels', () => {
    const profiles = [
      PROFILE,
      { id: 'gpu-b', label: '2× Test GPU', engine_id: 'engine-a' },
      { id: 'gpu-other', label: 'Other engine GPU', engine_id: 'engine-b' },
    ]
    expect(
      allowedGpuProfilesForPreset(
        { engine_id: 'engine-a', allowed_gpu_profiles: ['gpu-b', 'missing'] },
        profiles,
      ).map((profile) => profile.id),
    ).toEqual(['gpu-b'])
    expect(gpuProfileLabelForJob({ gpu_profile: 'gpu-b', engine_id: 'engine-a' }, profiles)).toBe(
      '2× Test GPU',
    )
    expect(
      gpuProfileLabelForJob({ gpu_profile_label: 'API label', gpu_profile: 'gpu-b' }, profiles),
    ).toBe('API label')
    expect(promptForJob({ params_json: JSON.stringify({ prompt: 'Persisted' }) })).toBe('Persisted')
    expect(promptForJob({ params: { prompt: 'Parsed' }, params_json: '{"prompt":"Old"}' })).toBe(
      'Parsed',
    )
  })
})
