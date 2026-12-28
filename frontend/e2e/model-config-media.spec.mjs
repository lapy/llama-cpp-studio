import { expect, test } from '@playwright/test'
import { installWorkspaceApi } from './fixtures/workspace.mjs'
import { engineDescriptors } from './fixtures/payloads.mjs'

const mediaHandler = {
  id: 'demo_handler',
  label: 'Demo media runner',
  enabled: true,
  runnable: true,
  ui_kind: 'native',
  artifact_formats: ['gguf'],
  tasks: ['image', 'video'],
  media_task_handler: true,
  media_task_kinds: [
    {
      id: 'image',
      label: 'Image',
      endpoint: '/v1/images/generations',
      presets: [
        { id: 'demo-image', label: 'Reference Image · Six Step' },
        { id: 'demo-image-alt', label: 'Image Alternate' },
      ],
      gpu_profiles: [
        { id: 'demo-gpu-4', label: '4× GPU TP4' },
        { id: 'demo-gpu-2', label: '2× GPU TP2' },
      ],
    },
    {
      id: 'video',
      label: 'Video',
      endpoint: '/v1/videos/generations',
      presets: [{ id: 'demo-video', label: 'Reference Video · Turbo 8' }],
      gpu_profiles: [
        { id: 'demo-gpu-4', label: '4× GPU TP4' },
        { id: 'demo-gpu-2', label: '2× GPU TP2' },
      ],
    },
  ],
}

test.beforeEach(async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 })
  await installWorkspaceApi(page, { audio: true })
  const descriptors = engineDescriptors()
  const baseEngineId = descriptors.engines[0]?.id
  const engines = descriptors.engines.map((engine, index) =>
    index === 0
      ? {
          ...engine,
          runnable: true,
          active_version: 'b4567',
          installed_versions: 1,
        }
      : engine,
  )
  await page.route('**/api/engines', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        ...descriptors,
        engines: [...engines, mediaHandler],
      }),
    }),
  )
  await page.route('**/api/models/demo-model/config', (route) => {
    if (route.request().method() !== 'GET') return route.continue()
    return route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        engine: baseEngineId,
        engines: { [baseEngineId]: {} },
        media_task_handler: 'demo_handler',
        media_task_presets: { image: 'demo-image-alt' },
        media_task_gpu_profiles: { video: 'demo-gpu-2' },
      }),
    })
  })
  await page.route('**/api/runtime/pending', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        applicable: true,
        pending: false,
        launch_manifests: true,
        requires_proxy_reload: false,
        changes: [],
        models: [],
      }),
    }),
  )
  await page.route('**/api/runtime/stale', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ applicable: true, stale: false, pending: false }),
    }),
  )
})

test('model configuration exposes descriptor-driven media task handler settings', async ({
  page,
}) => {
  await page.goto('/models/demo-model/config')
  await expect(page.locator('main h1').first()).toBeVisible()
  await expect(page.getByText('Media task handler', { exact: true })).toBeVisible()

  // The current handler and its per-kind overrides come from the saved config.
  await expect(page.locator('#media-task-handler')).toContainText('Demo media runner')
  await expect(page.locator('#media-task-preset-image')).toContainText('Image Alternate')
  await expect(page.locator('#media-task-gpu-profile-video')).toContainText('2× GPU TP2')

  const section = page.locator('.media-task-handler')
  await section.scrollIntoViewIfNeeded()
  await page.addStyleTag({ content: '#p-license-host{display:none!important}' })
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.waitForTimeout(100)
  await page.screenshot({
    path: 'docs/ui-review/model-config-media-task-1440.png',
    fullPage: true,
  })

  // The selected handler with per-kind selects must also fit narrow screens.
  await page.setViewportSize({ width: 390, height: 900 })
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1))
    .toBe(true)
  await page.setViewportSize({ width: 1440, height: 1000 })

  // Clearing the handler removes its per-kind fields and returns the endpoints
  // to plain-forward. Nothing here depends on a particular engine.
  await page.locator('#media-task-handler').click()
  await page
    .getByRole('option', { name: 'None — forward image & video endpoints to the serving engine' })
    .click()
  await expect(page.locator('#media-task-handler')).toContainText(
    'None — forward image & video endpoints to the serving engine',
  )
  await expect(page.locator('#media-task-preset-image')).toHaveCount(0)
  await expect(page.locator('#media-task-gpu-profile-video')).toHaveCount(0)
})
