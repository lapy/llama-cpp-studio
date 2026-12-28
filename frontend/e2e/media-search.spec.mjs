import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import fs from 'node:fs/promises'

import { installWorkspaceApi } from './fixtures/workspace.mjs'

const ENGINE_ID = 'media_engine'
const MODEL_ID = 'taskgen-media_engine-minimax_h3_ref2va_turbo8'
const PRESET_ID = 'minimax_h3_ref2va_turbo8'

function mediaSearchItem(installed = false) {
  return {
    id: `media_weights:${ENGINE_ID}--${PRESET_ID}`,
    provider: 'media_weights',
    provider_item_id: `${ENGINE_ID}--${PRESET_ID}`,
    display_name: 'MiniMax H3 Ref2VA · Turbo 8',
    description:
      'Video generation task model. Downloads the 7 pinned files this preset needs and registers a task-generation model.',
    artifact_format: 'safetensors',
    package_kind: 'media_bundle',
    family: 'Media engine',
    tasks: ['text-to-video'],
    compatible_engines: [ENGINE_ID],
    input_modalities: ['text', 'image'],
    output_modalities: ['video', 'audio'],
    features: ['media-weights', 'task-generation'],
    size_bytes: 59484346203,
    source: {
      provider: 'huggingface',
      id: 'Comfy-Org/MiniMax-H3',
      repo_id: 'Comfy-Org/MiniMax-H3',
      url: 'https://huggingface.co/Comfy-Org/MiniMax-H3',
    },
    metadata: {
      provider_label: 'Media weights',
      featured: true,
      raw: { catalog_id: PRESET_ID },
      preset_id: PRESET_ID,
      kind: 'video',
      task: 'text-to-video',
      model_id: MODEL_ID,
      installed,
      files_total: 7,
      files_present: installed ? 7 : 0,
      missing_files: installed ? 0 : 7,
    },
    install_variants: [
      {
        id: PRESET_ID,
        label: 'Pinned media bundle',
        method: 'media_bundle',
        method_label: 'Media weights',
        method_hint:
          'Downloads only the pinned files this recipe needs, verifies SHA-256, reuses shared components, and registers a task-generation model.',
        format: 'safetensors',
        installable: true,
        default: true,
        size_bytes: 59484346203,
        files: Array.from({ length: 7 }, (_, index) => ({
          role: 'media_weight',
          filename: `pinned-component-${index + 1}.safetensors`,
          size: 1024,
        })),
        installed,
        installed_files: installed ? 7 : 0,
        missing_files: installed ? 0 : 7,
        model_id: MODEL_ID,
      },
    ],
  }
}

function taskModelGroup() {
  return [
    {
      base_model_name: 'MiniMax H3 Ref2VA · Turbo 8',
      huggingface_id: `${ENGINE_ID}--${PRESET_ID}`,
      author: '',
      compatible_engines: [ENGINE_ID],
      tasks: ['text-to-video'],
      output_modalities: ['video', 'audio'],
      quantizations: [
        {
          id: MODEL_ID,
          name: 'MiniMax H3 Ref2VA · Turbo 8',
          file_size: 59484346203,
          quantization: 'task-generation',
          format: 'safetensors',
          compatible_engines: [ENGINE_ID],
          tasks: ['text-to-video'],
          output_modalities: ['video', 'audio'],
          task_generation: {
            managed: true,
            engine_id: ENGINE_ID,
            catalog_id: PRESET_ID,
            preset_id: PRESET_ID,
            kind: 'video',
            task: 'text-to-video',
            model_path: '/app/data/models/MiniMax-H3-Ref2VA',
            components: ['h3-tokenizer', 'h3-video-ref2va-int8'],
            files: Array.from({ length: 7 }, (_, index) => ({
              destination: `file-${index + 1}.safetensors`,
              size: 1024,
              sha256: 'a'.repeat(64),
            })),
          },
          config: { engine: ENGINE_ID, media_task_handler: ENGINE_ID },
          downloaded_at: '2026-12-28T12:00:00+00:00',
          has_config: true,
          config_reviewed: true,
        },
      ],
    },
  ]
}

function taskModelConfig() {
  return {
    engine: ENGINE_ID,
    engines: { [ENGINE_ID]: {} },
    media_task_handler: ENGINE_ID,
    media_task_presets: { video: PRESET_ID },
    media_task_gpu_profiles: { video: 'v100_tp4' },
    media_task_defaults: {
      aspect_ratio: '16:9',
      megapixels: 0.5,
      duration: 7,
      steps: 8,
      sol_vae: true,
    },
    media_task_reference_limit: 9,
  }
}

function mediaPresetPayload() {
  return {
    ready: true,
    presets: [
      {
        id: PRESET_ID,
        label: 'MiniMax H3 Ref2VA · Turbo 8',
        description: 'Ref2VA video with the Turbo 8-step LoRA.',
        engine_id: ENGINE_ID,
        engine_label: 'Media task engine',
        kind: 'video',
        kind_label: 'Video',
        model_path: '/app/data/models/MiniMax-H3-Ref2VA',
        params: [
          {
            key: 'aspect_ratio',
            label: 'Aspect ratio',
            type: 'enum',
            choices: ['21:9', '16:9', '16:9', '4:3', '1:1', '3:4', '9:16', '9:21'],
            default: '16:9',
          },
          {
            key: 'megapixels',
            label: 'Megapixels',
            type: 'number',
            min: 0.2,
            max: 1.5,
            default: 0.5,
          },
          { key: 'duration', label: 'Duration', type: 'integer', min: 3, max: 15, default: 5 },
          { key: 'steps', label: 'Denoising steps', type: 'integer', min: 1, max: 50, default: 8 },
          { key: 'sol_vae', label: 'Sol VAE decoder', type: 'boolean', default: true },
        ],
        defaults: {
          aspect_ratio: '16:9',
          megapixels: 0.5,
          duration: 5,
          steps: 8,
          sol_vae: true,
        },
        allowed_gpu_profiles: ['v100_tp4', 'v100_tp2'],
        max_reference_images: 9,
      },
    ],
    gpu_profiles: [
      { id: 'v100_tp4', label: '4× V100 TP4' },
      { id: 'v100_tp2', label: '2× V100 TP2' },
    ],
  }
}

function enginePayload() {
  return {
    engines: [
      {
        id: ENGINE_ID,
        label: 'Media task engine',
        runnable: true,
        enabled: true,
        installed_versions: 1,
        artifact_formats: ['safetensors'],
        media_task_handler: true,
        media_task_kinds: [
          {
            id: 'video',
            label: 'Video',
            endpoint: '/v1/videos/generations',
            presets: [{ id: PRESET_ID, label: 'MiniMax H3 Ref2VA · Turbo 8' }],
            gpu_profiles: [
              { id: 'v100_tp4', label: '4× V100 TP4' },
              { id: 'v100_tp2', label: '2× V100 TP2' },
            ],
          },
        ],
      },
    ],
  }
}

async function audit(page, testInfo, state) {
  const result = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'])
    .analyze()
  const reportPath = testInfo.outputPath(`${state}-accessibility.json`)
  await fs.mkdir(testInfo.outputDir, { recursive: true })
  await fs.writeFile(
    reportPath,
    JSON.stringify({ url: page.url(), violations: result.violations }, null, 2),
  )
  expect
    .soft(
      result.violations,
      `${state}: ${result.violations.map((v) => `${v.id}: ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`).join('; ')}`,
    )
    .toEqual([])
}

test('Media weights are downloaded and configured from Model Search only', async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ width: 1440, height: 1080 })
  await installWorkspaceApi(page)

  const state = {
    installed: false,
    installRequest: null,
    savedPayload: null,
    releaseEvent: null,
    eventServed: false,
  }
  const eventGate = new Promise((resolve) => {
    state.releaseEvent = resolve
  })

  await page.route('**/api/engines', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(enginePayload()),
    }),
  )
  await page.route('**/api/events', async (route) => {
    if (state.eventServed) {
      return route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: 'event: task_snapshot\ndata: {"tasks":[]}\n\n',
      })
    }
    await eventGate
    state.eventServed = true
    return route.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: `event: task_updated\ndata: ${JSON.stringify({
        task_id: 'media-install-1',
        type: 'media_weights_install',
        status: 'completed',
        progress: 100,
        metadata: {
          provider_item_id: `${ENGINE_ID}--${PRESET_ID}`,
          bundle_id: PRESET_ID,
          model_id: MODEL_ID,
        },
      })}\n\n`,
    })
  })
  await page.route('**/api/model-catalog/search', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        items: [mediaSearchItem(state.installed)],
        total: 1,
        page: 1,
        page_size: 20,
        has_more: false,
        provider_status: { media_weights: { available: true, label: 'Media weights' } },
        facets: {
          engines: [ENGINE_ID],
          tasks: ['text-to-video'],
          providers: ['media_weights'],
          install_methods: ['media_bundle'],
          output_modalities: ['video', 'audio'],
        },
      }),
    }),
  )
  await page.route('**/api/model-catalog/install', (route) => {
    state.installRequest = route.request().postDataJSON()
    state.installed = true
    state.releaseEvent()
    return route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ success: true, task_id: 'media-install-1', model_id: MODEL_ID }),
    })
  })
  await page.route(/\/api\/models$/, (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(state.installed ? taskModelGroup() : []),
    }),
  )
  await page.route('**/api/models/safetensors', (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: '[]' }),
  )
  await page.route(`**/api/models/${MODEL_ID}/config`, (route) => {
    if (route.request().method() === 'PUT') {
      state.savedPayload = route.request().postDataJSON()
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(state.savedPayload),
      })
    }
    return route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(state.savedPayload || taskModelConfig()),
    })
  })
  await page.route('**/api/media/presets', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(mediaPresetPayload()),
    }),
  )
  await page.route('**/api/operations/attention', (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: '{"operations":[]}' }),
  )
  await page.route('**/api/gpu-list', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ vendor: null, device_count: 0, gpus: [], cpu_only_mode: true }),
    }),
  )

  await page.goto('/search')
  await page.getByRole('textbox', { name: 'Search models', exact: true }).fill('MiniMax H3')
  await page.getByRole('button', { name: 'Search', exact: true }).click()

  const card = page.locator('.catalog-card').filter({ hasText: 'MiniMax H3 Ref2VA' })
  await expect(card).toBeVisible()
  await expect(card).toContainText('Video generation')
  await expect(card.getByText('Media weights', { exact: true }).first()).toBeVisible()
  await expect(card.getByText('7 files', { exact: false })).toBeVisible()
  await audit(page, testInfo, 'search-media-weights')
  // The relevant Search task filter category is offered by the same controls.
  await page.getByRole('combobox', { name: 'Task' }).click()
  await expect(page.getByRole('option', { name: 'Video generation', exact: true })).toBeVisible()
  await page.keyboard.press('Escape')

  await card.getByRole('button', { name: /Download Pinned media bundle/ }).click()
  const configure = card.getByRole('button', { name: /Configure Pinned media bundle/ })
  await expect(configure).toBeVisible()
  expect(state.installRequest.provider).toBe('media_weights')
  expect(state.installRequest.provider_item_id).toBe(`${ENGINE_ID}--${PRESET_ID}`)

  await configure.click()
  await expect(page).toHaveURL(new RegExp(`/models/${MODEL_ID}/config$`))
  await expect(page.getByRole('heading', { name: 'Task generation' })).toBeVisible()
  await expect(page.getByText('Default generation parameters')).toBeVisible()
  await expect(page.getByRole('tab', { name: 'Runtime', exact: true })).toHaveCount(0)
  await expect(page.getByRole('tab', { name: 'Launch', exact: true })).toHaveCount(0)
  await audit(page, testInfo, 'task-generation-config')

  await page.locator('#taskgen-param-aspect_ratio').click()
  await page.getByRole('option', { name: '9:16', exact: true }).click()
  await page.getByRole('button', { name: 'Save changes' }).click()
  await expect.poll(() => state.savedPayload).not.toBeNull()
  expect(state.savedPayload.media_task_handler).toBe(ENGINE_ID)
  expect(state.savedPayload.media_task_presets).toEqual({ video: PRESET_ID })
  expect(state.savedPayload.media_task_gpu_profiles).toEqual({ video: 'v100_tp4' })
  expect(state.savedPayload.media_task_defaults.aspect_ratio).toBe('9:16')
  expect(state.savedPayload.media_task_defaults.steps).toBe(8)
  expect(state.savedPayload.media_task_reference_limit).toBe(9)

  await page.getByRole('button', { name: 'Open in Media' }).click()
  await expect(page).toHaveURL(/\/media\?view=generate/)
  await expect(page.locator('#media-prompt')).toBeVisible()
  await expect(page.locator('#media-preset')).toBeVisible()
  await page.locator('[data-testid="advanced-settings"] summary').click()
  await expect(page.getByRole('combobox', { name: 'Aspect ratio' })).toContainText('9:16')

  await page.goto('/models')
  const libraryCard = page.locator('.model-group').filter({ hasText: 'MiniMax H3 Ref2VA' })
  await expect(libraryCard.getByRole('button', { name: /Configure/ }).first()).toBeVisible()
  await expect(libraryCard.getByRole('button', { name: /^Start / })).toHaveCount(0)
})
