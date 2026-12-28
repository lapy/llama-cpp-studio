/**
 * Generic manifest-driven fixtures for the Media workspace review.
 *
 * Everything here is illustrative data owned by the fixture: no engine IDs and
 * no engine-specific branches. The descriptors mirror `GET /api/media/presets`.
 */
import { readFileSync } from 'node:fs'

const HERE = new URL('./media/', import.meta.url)
const IMAGE_BYTES = readFileSync(new URL('gallery-image.png', HERE))
const VIDEO_BYTES = readFileSync(new URL('gallery-video.mp4', HERE))
const REF_ONE_BYTES = readFileSync(new URL('reference-one.png', HERE))
const REF_TWO_BYTES = readFileSync(new URL('reference-two.png', HERE))
const AUDIO_BYTES = readFileSync(new URL('gallery-audio.wav', HERE))

export const MEDIA_VIDEO_ID = 'a1'.repeat(16)
export const MEDIA_COMPLETED_VIDEO_ID = 'b2'.repeat(16)
export const MEDIA_COMPLETED_IMAGE_ID = 'c3'.repeat(16)
export const MEDIA_SECOND_VIDEO_ID = 'b4'.repeat(16)
export const MEDIA_SECOND_IMAGE_ID = 'c5'.repeat(16)
export const MEDIA_REF_ONE = 'e5'.repeat(16)
export const MEDIA_REF_TWO = 'f6'.repeat(16)
export const MEDIA_AUDIO_SPEECH_ID = 'a7'.repeat(16)
export const MEDIA_AUDIO_MUSIC_ID = 'b8'.repeat(16)

const VIDEO_STAGES = [
  { id: 'loading', label: 'Loading model' },
  { id: 'encoding', label: 'Encoding prompt' },
  { id: 'denoise', label: 'Denoising' },
  { id: 'sol_vae_decode', label: 'Decoding latents' },
  { id: 'muxing', label: 'Muxing audio and video' },
  { id: 'postprocessing', label: 'Verifying output' },
]

const IMAGE_STAGES = [
  { id: 'loading', label: 'Loading model' },
  { id: 'encoding', label: 'Encoding prompt' },
  { id: 'denoise', label: 'Denoising' },
  { id: 'saving', label: 'Saving PNG' },
  { id: 'postprocessing', label: 'Verifying output' },
]

export function mediaVideoPreset() {
  return {
    id: 'demo_video',
    label: 'Reference Video · Turbo 8',
    description: 'Reference-to-video with a fast 8-step LoRA and stereo audio.',
    kind: 'video',
    kind_label: 'Video',
    engine_id: 'demo_media',
    engine_label: 'Demo Media',
    subcommand: ['video'],
    defaults: {
      aspect_ratio: '16:9',
      megapixels: 0.5,
      duration: 5,
      steps: 8,
      sol_vae: true,
    },
    params: [
      {
        key: 'aspect_ratio',
        label: 'Aspect ratio',
        type: 'enum',
        default: '16:9',
        choices: ['16:9', '9:16', '1:1', '21:9'],
        description: 'Output framing. Width follows the target megapixels.',
        placeholder: '',
      },
      {
        key: 'megapixels',
        label: 'Megapixels',
        type: 'number',
        default: 0.5,
        choices: [],
        min: 0.2,
        max: 1.5,
        step: 0.05,
        description: 'Target output area before the canvas is rounded.',
        placeholder: '',
      },
      {
        key: 'duration',
        label: 'Duration (seconds)',
        type: 'integer',
        default: 5,
        choices: [],
        min: 3,
        max: 15,
        step: 1,
        description: 'Clip length in seconds, with synchronized audio.',
        placeholder: '',
      },
      {
        key: 'steps',
        label: 'Denoising steps',
        type: 'integer',
        default: 8,
        choices: [],
        min: 1,
        max: 50,
        step: 1,
        description: 'Flow-matching denoising steps.',
        placeholder: '',
      },
      {
        key: 'sol_vae',
        label: 'Sol VAE decoder',
        type: 'boolean',
        default: true,
        choices: [],
        description: 'Use the fast 24-layer decoder when it is available.',
        placeholder: '',
      },
    ],
    allowed_gpu_profiles: ['v100_tp4', 'v100_tp2'],
    max_reference_images: 9,
    prompt: {
      label: 'Prompt',
      required: true,
      max_length: 4000,
      placeholder: 'Describe the shot, action, camera, and sound. Use <Picture 1> for references.',
    },
    output: {
      mode: 'file',
      artifact: 'output.mp4',
      mime_type: 'video/mp4',
      media_kind: 'video',
      pattern: null,
    },
    stages: VIDEO_STAGES,
  }
}

export function mediaImagePreset() {
  return {
    id: 'demo_image',
    label: 'Reference Image · Six Step',
    description: 'Text-to-image PNG generation with optional literal prompting.',
    kind: 'image',
    kind_label: 'Image',
    engine_id: 'demo_media',
    engine_label: 'Demo Media',
    subcommand: ['image'],
    defaults: {
      size: '1024x1024',
      seed: 42,
      literal_prompt: false,
    },
    params: [
      {
        key: 'size',
        label: 'Output size',
        type: 'enum',
        default: '1024x1024',
        choices: ['1024x1024', '1344x768', '768x1344', '1280x720', '1920x1080'],
        description: 'Delivered PNG dimensions.',
        placeholder: '',
      },
      {
        key: 'seed',
        label: 'Seed',
        type: 'integer',
        default: 42,
        choices: [],
        min: 0,
        max: 4294967295,
        step: 1,
        description: 'Deterministic noise seed.',
        placeholder: '',
      },
      {
        key: 'literal_prompt',
        label: 'Literal prompt',
        type: 'boolean',
        default: false,
        choices: [],
        description: 'Preserve the prompt exactly without local composition hints.',
        placeholder: '',
      },
    ],
    allowed_gpu_profiles: ['v100_tp4', 'v100_tp2'],
    max_reference_images: 0,
    prompt: {
      label: 'Prompt',
      required: true,
      max_length: 4000,
      placeholder: 'Describe the scene, subject, lighting, and style.',
    },
    output: {
      mode: 'directory',
      artifact: 'output.png',
      mime_type: 'image/png',
      media_kind: 'image',
      pattern: '*.png',
    },
    stages: IMAGE_STAGES,
  }
}

export function mediaPresets() {
  return {
    ready: true,
    capabilities: [
      {
        engine_id: 'demo_media',
        engine_label: 'Demo Media',
        ready: true,
        probed_at: '2026-12-28T13:15:00.000Z',
        binary_path: '/opt/demo-media/bin',
        checks: [
          { id: 'version', label: 'Version', status: 'ok', detail: 'matched 2.1.x' },
          {
            id: 'doctor',
            label: 'Doctor / ABI',
            status: 'ok',
            detail: 'JSON expectations matched',
          },
          {
            id: 'help:video',
            label: 'Video CLI scan',
            status: 'ok',
            detail: 'all declared flags advertised',
          },
          {
            id: 'help:image',
            label: 'Image CLI scan',
            status: 'ok',
            detail: 'all declared flags advertised',
          },
        ],
      },
    ],
    presets: [mediaVideoPreset(), mediaImagePreset()],
    gpu_profiles: [
      {
        id: 'v100_tp4',
        label: '4× V100 TP4',
        engine_id: 'demo_media',
        devices: [0, 1, 2, 3],
        flags: [],
        safety_floor_mib: 1024,
        evicts: ['demo-chat'],
        leased: false,
      },
      {
        id: 'v100_tp2',
        label: '2× V100 TP2',
        engine_id: 'demo_media',
        devices: [0, 1],
        flags: ['--compact'],
        safety_floor_mib: 1024,
        evicts: [],
        leased: false,
      },
    ],
  }
}

export function mediaActiveJob() {
  const now = Date.now()
  const createdAt = new Date(now - 16_000).toISOString()
  const startedAt = new Date(now - 15_000).toISOString()
  return {
    id: MEDIA_VIDEO_ID,
    kind: 'video',
    status: 'running',
    preset_id: 'demo_video',
    engine_id: 'demo_media',
    gpu_profile: 'v100_tp4',
    gpu_profile_label: '4× V100 TP4',
    params_json: JSON.stringify({
      prompt:
        'A golden retriever runs along a sunlit beach, <Picture 1> as the reference for the dog, gentle ocean waves and a warm breeze.',
      ref_asset_ids: [MEDIA_REF_ONE],
      aspect_ratio: '16:9',
      megapixels: 0.5,
      duration: 5,
      steps: 8,
      sol_vae: true,
    }),
    params: {
      prompt:
        'A golden retriever runs along a sunlit beach, <Picture 1> as the reference for the dog, gentle ocean waves and a warm breeze.',
      ref_asset_ids: [MEDIA_REF_ONE],
      aspect_ratio: '16:9',
      megapixels: 0.5,
      duration: 5,
      steps: 8,
      sol_vae: true,
    },
    progress_json: JSON.stringify({
      stage: 'denoise',
      step: 5,
      total_steps: 8,
      elapsed_s: 14.2,
      message: null,
    }),
    progress: { stage: 'denoise', step: 5, total_steps: 8, elapsed_s: 14.2, message: null },
    pid: 48219,
    pgid: 48219,
    artifact_path: null,
    artifact_url: null,
    media_meta_json: null,
    media_meta: null,
    error: null,
    created_at: createdAt,
    started_at: startedAt,
    finished_at: null,
    events_url: `/api/media/jobs/${MEDIA_VIDEO_ID}/events`,
  }
}

function makeCompletedJob(overrides) {
  return {
    id: MEDIA_COMPLETED_VIDEO_ID,
    kind: 'video',
    status: 'completed',
    preset_id: 'demo_video',
    engine_id: 'demo_media',
    gpu_profile: 'v100_tp4',
    gpu_profile_label: '4× V100 TP4',
    params_json: '{}',
    params: {},
    progress_json: '{"stage":"completed","elapsed_s":18.2}',
    progress: { stage: 'completed', step: null, total_steps: null, elapsed_s: 18.2, message: null },
    pid: 39101,
    pgid: 39101,
    artifact_path: `jobs/${MEDIA_COMPLETED_VIDEO_ID}/output.mp4`,
    artifact_url: `/api/media/artifacts/${MEDIA_COMPLETED_VIDEO_ID}`,
    media_meta_json: '{}',
    media_meta: {},
    error: null,
    created_at: '2026-12-28T13:20:00.000Z',
    started_at: '2026-12-28T13:20:00.000Z',
    finished_at: '2026-12-28T13:20:18.200Z',
    events_url: `/api/media/jobs/${MEDIA_COMPLETED_VIDEO_ID}/events`,
    ...overrides,
  }
}

export function mediaCompletedJobs() {
  const teapotPrompt =
    'A red ceramic teapot on a sunlit wooden table, steam curling upward, soft morning light, shallow depth of field.'
  const beachPrompt =
    'A golden retriever running along a sunlit beach at golden hour, sea spray catching the light.'
  const cranePrompt =
    'A coral-blue origami crane balanced on a mossy stone, dewdrops gleaming in soft morning light.'
  const gardenPrompt = 'A quiet greenhouse full of ferns and peach-colored orchids after rain.'
  return [
    makeCompletedJob({
      id: MEDIA_COMPLETED_VIDEO_ID,
      gpu_profile: 'v100_tp4',
      gpu_profile_label: '4× V100 TP4',
      artifact_path: `jobs/${MEDIA_COMPLETED_VIDEO_ID}/output.mp4`,
      artifact_url: `/api/media/artifacts/${MEDIA_COMPLETED_VIDEO_ID}`,
      params_json: JSON.stringify({
        prompt: teapotPrompt,
        ref_asset_ids: [MEDIA_REF_ONE, MEDIA_REF_TWO],
        aspect_ratio: '21:9',
        megapixels: 0.75,
        duration: 8,
        steps: 12,
        sol_vae: false,
      }),
      params: {
        prompt: teapotPrompt,
        ref_asset_ids: [MEDIA_REF_ONE, MEDIA_REF_TWO],
        aspect_ratio: '21:9',
        megapixels: 0.75,
        duration: 8,
        steps: 12,
        sol_vae: false,
      },
      media_meta_json: JSON.stringify({
        width: 1344,
        height: 768,
        fps: 24,
        duration: 5.17,
        audio_sample_rate: 32000,
        has_audio: true,
      }),
      media_meta: {
        width: 1344,
        height: 768,
        fps: 24,
        duration: 5.17,
        audio_sample_rate: 32000,
        has_audio: true,
      },
      started_at: '2026-12-28T13:20:00.000Z',
      finished_at: '2026-12-28T13:20:18.200Z',
      progress: {
        stage: 'completed',
        step: null,
        total_steps: null,
        elapsed_s: 18.2,
        message: null,
      },
      events_url: `/api/media/jobs/${MEDIA_COMPLETED_VIDEO_ID}/events`,
    }),
    makeCompletedJob({
      id: MEDIA_COMPLETED_IMAGE_ID,
      kind: 'image',
      preset_id: 'demo_image',
      gpu_profile: 'v100_tp4',
      gpu_profile_label: '4× V100 TP4',
      artifact_path: `jobs/${MEDIA_COMPLETED_IMAGE_ID}/output.png`,
      artifact_url: `/api/media/artifacts/${MEDIA_COMPLETED_IMAGE_ID}`,
      params_json: JSON.stringify({
        prompt: cranePrompt,
        ref_asset_ids: [],
        size: '1024x1024',
        seed: 42,
        literal_prompt: false,
      }),
      params: {
        prompt: cranePrompt,
        ref_asset_ids: [],
        size: '1024x1024',
        seed: 42,
        literal_prompt: false,
      },
      media_meta_json: JSON.stringify({ width: 1024, height: 1024, format: 'png' }),
      media_meta: { width: 1024, height: 1024, format: 'png' },
      started_at: '2026-12-28T13:21:00.000Z',
      finished_at: '2026-12-28T13:21:04.600Z',
      progress: {
        stage: 'completed',
        step: null,
        total_steps: null,
        elapsed_s: 4.6,
        message: null,
      },
      events_url: `/api/media/jobs/${MEDIA_COMPLETED_IMAGE_ID}/events`,
    }),
    makeCompletedJob({
      id: MEDIA_SECOND_VIDEO_ID,
      gpu_profile: 'v100_tp2',
      gpu_profile_label: '2× V100 TP2',
      artifact_path: `jobs/${MEDIA_SECOND_VIDEO_ID}/output.mp4`,
      artifact_url: `/api/media/artifacts/${MEDIA_SECOND_VIDEO_ID}`,
      params_json: JSON.stringify({
        prompt: beachPrompt,
        ref_asset_ids: [MEDIA_REF_ONE],
        aspect_ratio: '16:9',
        megapixels: 0.5,
        duration: 5,
        steps: 8,
        sol_vae: true,
      }),
      params: {
        prompt: beachPrompt,
        ref_asset_ids: [MEDIA_REF_ONE],
        aspect_ratio: '16:9',
        megapixels: 0.5,
        duration: 5,
        steps: 8,
        sol_vae: true,
      },
      media_meta_json: JSON.stringify({
        width: 960,
        height: 544,
        fps: 24,
        duration: 5,
        audio_sample_rate: 32000,
        has_audio: true,
      }),
      media_meta: {
        width: 960,
        height: 544,
        fps: 24,
        duration: 5,
        audio_sample_rate: 32000,
        has_audio: true,
      },
      started_at: '2026-12-28T12:55:00.000Z',
      finished_at: '2026-12-28T12:55:21.400Z',
      progress: {
        stage: 'completed',
        step: null,
        total_steps: null,
        elapsed_s: 21.4,
        message: null,
      },
      events_url: `/api/media/jobs/${MEDIA_SECOND_VIDEO_ID}/events`,
    }),
    makeCompletedJob({
      id: MEDIA_SECOND_IMAGE_ID,
      kind: 'image',
      preset_id: 'demo_image',
      gpu_profile: 'v100_tp2',
      gpu_profile_label: '2× V100 TP2',
      artifact_path: `jobs/${MEDIA_SECOND_IMAGE_ID}/output.png`,
      artifact_url: `/api/media/artifacts/${MEDIA_SECOND_IMAGE_ID}`,
      params_json: JSON.stringify({
        prompt: gardenPrompt,
        ref_asset_ids: [],
        size: '1344x768',
        seed: 124,
        literal_prompt: true,
      }),
      params: {
        prompt: gardenPrompt,
        ref_asset_ids: [],
        size: '1344x768',
        seed: 124,
        literal_prompt: true,
      },
      media_meta_json: JSON.stringify({ width: 1344, height: 768, format: 'png' }),
      media_meta: { width: 1344, height: 768, format: 'png' },
      started_at: '2026-12-28T12:50:00.000Z',
      finished_at: '2026-12-28T12:50:05.200Z',
      progress: {
        stage: 'completed',
        step: null,
        total_steps: null,
        elapsed_s: 5.2,
        message: null,
      },
      events_url: `/api/media/jobs/${MEDIA_SECOND_IMAGE_ID}/events`,
    }),
  ]
}

/** Persisted audio results returned by `/api/media/audio-results`. */
export function mediaAudioResults() {
  const speech = 'The quick brown fox jumps over the lazy dog.'
  const music = 'A warm lo-fi piano loop with soft rain and vinyl crackle.'
  return [
    {
      id: MEDIA_AUDIO_SPEECH_ID,
      kind: 'audio',
      label: 'Speech · Demo Voice',
      filename: 'speech.wav',
      mime_type: 'audio/wav',
      size: AUDIO_BYTES.length,
      duration_s: 1.2,
      model_id: 'audio-demo',
      model_label: 'Demo Voice',
      task: 'tts',
      task_label: 'Speech',
      prompt: speech,
      input: { text: speech },
      sample_rate: 16000,
      channels: 1,
      created_at: '2026-12-28T13:31:00.000Z',
      url: `/api/media/audio-results/${MEDIA_AUDIO_SPEECH_ID}/audio`,
    },
    {
      id: MEDIA_AUDIO_MUSIC_ID,
      kind: 'audio',
      label: 'Music · Lo-fi sketch',
      filename: 'music-loop.wav',
      mime_type: 'audio/wav',
      size: AUDIO_BYTES.length,
      duration_s: 1.2,
      model_id: 'audio-music-demo',
      model_label: 'Demo Music',
      task: 'music',
      task_label: 'Music',
      prompt: music,
      input: { prompt: music },
      sample_rate: 16000,
      channels: 1,
      created_at: '2026-12-28T13:30:00.000Z',
      url: `/api/media/audio-results/${MEDIA_AUDIO_MUSIC_ID}/audio`,
    },
  ]
}

export function mediaActiveLogs() {
  return [
    {
      seq: 1,
      line: '{"load_ms": 4123.2, "devices": 4, "packed": false, "lora": true, "sol_vae": true}',
      ts: '2026-12-28T13:20:04.000Z',
    },
    { seq: 2, line: 'encoding prompt · 86 tokens', ts: '2026-12-28T13:20:04.800Z' },
    { seq: 3, line: 'denoise step 1/8 · 1.82s', ts: '2026-12-28T13:20:06.200Z' },
    { seq: 4, line: 'denoise step 2/8 · 1.76s', ts: '2026-12-28T13:20:08.000Z' },
    { seq: 5, line: 'denoise step 3/8 · 1.75s', ts: '2026-12-28T13:20:09.700Z' },
    { seq: 6, line: 'denoise step 4/8 · 1.81s', ts: '2026-12-28T13:20:11.500Z' },
    { seq: 7, line: 'denoise step 5/8 · 1.78s', ts: '2026-12-28T13:20:13.300Z' },
  ]
}

export function mediaSnapshot(job, progress = null, logs = null) {
  return {
    job,
    progress: progress || job.progress,
    logs: logs || [],
    done: false,
  }
}

/**
 * Install manifest-driven media routes after `installWorkspaceApi(page)`.
 * Returns mutable state so specs can inspect mutations (cancel/delete/submit).
 */
export async function installMediaApi(
  page,
  { active = null, completed = mediaCompletedJobs(), audioResults = mediaAudioResults() } = {},
) {
  const state = {
    active: active ? globalThis.structuredClone(active) : null,
    completed: globalThis.structuredClone(completed),
    audioResults: globalThis.structuredClone(audioResults),
    submitted: null,
    audioSubmitted: null,
    assets: {
      [MEDIA_REF_ONE]: { filename: 'reference-one.png', bytes: REF_ONE_BYTES, mime: 'image/png' },
      [MEDIA_REF_TWO]: { filename: 'reference-two.png', bytes: REF_TWO_BYTES, mime: 'image/png' },
    },
  }
  await page.route('**/api/media/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname
    const method = request.method()
    const json = (body, status = 200) =>
      route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })

    if (path === '/api/media/presets' && method === 'GET') {
      return json(mediaPresets())
    }
    if (path === '/api/media/jobs' && method === 'GET') {
      const status = url.searchParams.get('status')
      const kind = url.searchParams.get('kind')
      const limit = Number(url.searchParams.get('limit') || 50)
      const offset = Number(url.searchParams.get('offset') || 0)
      let rows
      if (status) rows = state.completed.filter((job) => job.status === status)
      else if (kind) rows = state.completed.filter((job) => job.kind === kind)
      else rows = state.completed
      if (!status && !kind && state.active) rows = [state.active, ...rows]
      return json({ items: rows.slice(offset, offset + limit), total: rows.length, limit, offset })
    }
    if (path === '/api/media/jobs' && method === 'POST') {
      const body = request.postDataJSON()
      const preset = mediaPresets().presets.find((item) => item.id === body.preset_id)
      const params = {
        prompt: body.prompt,
        ref_asset_ids: [...(body.ref_asset_ids || [])],
        ...(preset?.defaults || {}),
        ...(body.params || {}),
      }
      const job = {
        ...mediaActiveJob(),
        id: 'd4'.repeat(16),
        status: 'queued',
        preset_id: body.preset_id,
        kind: preset?.kind || 'video',
        gpu_profile: body.gpu_profile,
        gpu_profile_label:
          mediaPresets().gpu_profiles.find((item) => item.id === body.gpu_profile)?.label ||
          body.gpu_profile,
        params,
        params_json: JSON.stringify(params),
        progress: { stage: 'queued', step: null, total_steps: null, elapsed_s: 0, message: null },
        progress_json: '{"stage":"queued"}',
        created_at: new Date().toISOString(),
        started_at: null,
        events_url: `/api/media/jobs/${'d4'.repeat(16)}/events`,
      }
      state.active = job
      state.submitted = { body, job }
      await page.evaluate((created) => {
        window.__mediaEventJob = created
      }, job)
      return json(job, 202)
    }
    if (path === '/api/media/audio-results' && method === 'GET') {
      const limit = Number(url.searchParams.get('limit') || 50)
      const offset = Number(url.searchParams.get('offset') || 0)
      const rows = state.audioResults
      return json({
        items: rows.slice(offset, offset + limit),
        total: rows.length,
        limit,
        offset,
      })
    }
    if (path === '/api/media/audio-results' && method === 'POST') {
      const text = (request.postDataBuffer() || Buffer.from('')).toString('latin1')
      const field = (name) => {
        const match = new RegExp(`name="${name}"\\r\\n\\r\\n([^\\r\\n]*)`).exec(text)
        return match ? match[1] : ''
      }
      const id = '99'.repeat(16)
      const item = {
        ...mediaAudioResults()[0],
        id,
        label: field('label') || 'Saved audio',
        filename: field('filename') || 'audio.wav',
        prompt: field('prompt') || null,
        model_id: field('model_id') || null,
        model_label: field('model_label') || null,
        task: field('task') || null,
        task_label: field('task_label') || null,
        input: null,
        created_at: new Date().toISOString(),
        url: `/api/media/audio-results/${id}/audio`,
      }
      state.audioResults.unshift(item)
      state.audioSubmitted = item
      return json(item, 201)
    }
    if (path.startsWith('/api/media/audio-results/') && path.endsWith('/audio')) {
      const id = path.split('/').slice(-2)[0]
      const item = state.audioResults.find((row) => row.id === id)
      if (!item) return json({ detail: 'Audio result not found' }, 404)
      const range = request.headers()['range'] || ''
      const match = /^bytes=(\d+)-(\d*)$/.exec(range)
      if (match) {
        const start = Number(match[1])
        const end = match[2]
          ? Math.min(Number(match[2]), AUDIO_BYTES.length - 1)
          : AUDIO_BYTES.length - 1
        if (start > end || start >= AUDIO_BYTES.length) {
          return route.fulfill({
            status: 416,
            headers: { 'content-range': `bytes */${AUDIO_BYTES.length}` },
          })
        }
        return route.fulfill({
          status: 206,
          headers: {
            'content-type': 'audio/wav',
            'accept-ranges': 'bytes',
            'content-range': `bytes ${start}-${end}/${AUDIO_BYTES.length}`,
            'content-length': String(end - start + 1),
          },
          body: AUDIO_BYTES.subarray(start, end + 1),
        })
      }
      return route.fulfill({
        status: 200,
        headers: {
          'content-type': 'audio/wav',
          'accept-ranges': 'bytes',
          'content-length': String(AUDIO_BYTES.length),
        },
        body: AUDIO_BYTES,
      })
    }
    if (path.startsWith('/api/media/audio-results/') && method === 'DELETE') {
      const id = path.split('/').pop()
      state.audioResults = state.audioResults.filter((row) => row.id !== id)
      return route.fulfill({ status: 204, body: '' })
    }
    if (path.startsWith('/api/media/audio-results/') && method === 'GET') {
      const id = path.split('/').pop()
      const item = state.audioResults.find((row) => row.id === id)
      return item ? json(item) : json({ detail: 'Audio result not found' }, 404)
    }
    if (path === '/api/media/assets' && method === 'POST') {
      const assetId = MEDIA_REF_ONE
      state.assets[assetId] = { ...state.assets[assetId] }
      return json({
        asset_id: assetId,
        url: `/api/media/assets/${assetId}`,
        sha256: assetId + '0'.repeat(32),
        mime_type: 'image/png',
        size: REF_ONE_BYTES.length,
        filename: `${assetId}.png`,
      })
    }
    if (path.startsWith('/api/media/assets/') && method === 'GET') {
      const assetId = path.split('/').pop()
      const asset = state.assets[assetId] || state.assets[MEDIA_REF_ONE]
      return route.fulfill({ status: 200, contentType: asset.mime, body: asset.bytes })
    }
    if (path.startsWith('/api/media/artifacts/') && method === 'GET') {
      const id = path.split('/').pop()
      const job = state.completed.find((item) => item.id === id)
      const image = job?.kind === 'image'
      return route.fulfill({
        status: 200,
        contentType: image ? 'image/png' : 'video/mp4',
        body: image ? IMAGE_BYTES : VIDEO_BYTES,
      })
    }
    if (path.endsWith('/cancel') && method === 'POST') {
      const id = path.split('/').slice(-2)[0]
      if (state.active?.id === id) {
        state.active = {
          ...state.active,
          status: 'cancelled',
          error: 'Cancelled by user',
          finished_at: new Date().toISOString(),
        }
        return json(state.active)
      }
      return json({ detail: 'Media job already finished' }, 409)
    }
    if (path.startsWith('/api/media/jobs/') && method === 'DELETE') {
      const id = path.split('/').pop()
      state.completed = state.completed.filter((job) => job.id !== id)
      if (state.active?.id === id) state.active = null
      return route.fulfill({ status: 204, body: '' })
    }
    if (path.startsWith('/api/media/jobs/') && method === 'GET') {
      const id = path.split('/').pop()
      const job =
        state.active?.id === id ? state.active : state.completed.find((item) => item.id === id)
      return job ? json(job) : json({ detail: 'Media job not found' }, 404)
    }
    return route.fallback()
  })
  return state
}

/**
 * Deterministic in-page EventSource substitute. The browser receives the same
 * snapshot/progress/log event shapes as the real service while a selected
 * fixture job stays live for visual review.
 */
export async function installMediaEventSource(
  page,
  { job = null, progress = null, logs = [] } = {},
) {
  await page.addInitScript(
    ({ defaultJob, defaultProgress, defaultLogs }) => {
      window.__mediaEventSources = []
      window.__mediaEventJob = defaultJob
      class ReviewEventSource {
        constructor(url, options) {
          this.url = String(url)
          this.options = options || {}
          this.listeners = {}
          this.closed = false
          this.readyState = 0
          window.__mediaEventSources.push(this)
          setTimeout(() => {
            if (this.closed) return
            this.readyState = 1
            const current = window.__mediaEventJob || defaultJob
            this.onopen?.({ type: 'open' })
            if (!current) return
            this.emit('snapshot', {
              job: current,
              progress: defaultProgress || current.progress,
              logs: defaultLogs || [],
              done: false,
            })
          }, 60)
          setTimeout(() => {
            if (this.closed || !window.__mediaEventJob) return
            this.emit('progress', {
              stage: 'denoise',
              step: 6,
              total_steps: 8,
              elapsed_s: 15.1,
              message: null,
            })
          }, 600)
          setTimeout(() => {
            if (this.closed || !window.__mediaEventJob) return
            this.emit('log', {
              seq: 8,
              line: 'denoise step 6/8 · 1.74s',
              ts: new Date().toISOString(),
            })
          }, 900)
        }
        addEventListener(name, callback) {
          if (!this.listeners[name]) this.listeners[name] = []
          this.listeners[name].push(callback)
        }
        removeEventListener(name, callback) {
          this.listeners[name] = (this.listeners[name] || []).filter((item) => item !== callback)
        }
        emit(name, data) {
          if (this.closed) return
          const event = { type: name, data: JSON.stringify(data) }
          for (const callback of this.listeners[name] || []) callback(event)
        }
        close() {
          this.closed = true
          this.readyState = 2
        }
      }
      window.EventSource = ReviewEventSource
    },
    { defaultJob: job, defaultProgress: progress, defaultLogs: logs },
  )
}

export const MEDIA_SAMPLE_BYTES = {
  image: IMAGE_BYTES,
  video: VIDEO_BYTES,
  referenceOne: REF_ONE_BYTES,
  referenceTwo: REF_TWO_BYTES,
}
