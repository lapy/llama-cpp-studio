import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { installWorkspaceApi } from './fixtures/workspace.mjs'
import {
  installMediaApi,
  installMediaEventSource,
  mediaActiveJob,
  mediaActiveLogs,
  mediaCompletedJobs,
  mediaAudioResults,
  MEDIA_COMPLETED_VIDEO_ID,
  MEDIA_REF_ONE,
  MEDIA_REF_TWO,
} from './fixtures/media.mjs'

const REVIEW_DIR = fileURLToPath(new URL('../../docs/ui-review', import.meta.url))
const HUB_SECTIONS = '[aria-label="Media sections"]'

async function capture(page, filename, { fullPage = true } = {}) {
  await page.evaluate(() => document.fonts?.ready)
  await page.screenshot({
    path: path.join(REVIEW_DIR, filename),
    fullPage,
    animations: 'disabled',
    caret: 'hide',
  })
}

async function hideDevLicenseBanner(page) {
  // The local review environment has no PrimeVue commercial key. Its fixed
  // development-only watermark is unrelated to Studio; suppress it for the
  // layout evidence only (production builds supply VITE_PRIMEUI_LICENSE).
  await page.addStyleTag({ content: '#p-license-host{display:none!important}' })
}

async function primeFullPage(page) {
  // Scroll through the page so lazy gallery images load, then return to the
  // top before a full-page capture (fixed headers stay at the viewport top).
  await page.evaluate(async () => {
    const step = Math.max(240, window.innerHeight - 120)
    for (let y = 0; y <= document.documentElement.scrollHeight; y += step) {
      window.scrollTo(0, y)
      await new Promise((resolve) => setTimeout(resolve, 40))
    }
    window.scrollTo(0, 0)
  })
  await page.waitForTimeout(150)
}

async function auditMedia(page, state) {
  const result = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'])
    .analyze()
  expect
    .soft(
      result.violations,
      `${state}: ${result.violations
        .map(
          (violation) =>
            `${violation.id}: ${violation.nodes.map((node) => node.target.join(' ')).join(', ')}`,
        )
        .join('; ')}`,
    )
    .toEqual([])
}

function hubTab(page, name) {
  return page.locator(HUB_SECTIONS).getByRole('tab', { name, exact: true })
}

async function installEmptyEvents(page) {
  await page.route('**/api/events', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'text/event-stream',
      body: 'event: task_snapshot\ndata: {"tasks":[]}\n\n',
    }),
  )
}

test('Generate subtab shows the live run and composer, with Gallery moved to its own subtab', async ({
  page,
}) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'))
  await installWorkspaceApi(page)
  const active = mediaActiveJob()
  await installMediaApi(page, { active, completed: mediaCompletedJobs() })
  await installMediaEventSource(page, {
    job: active,
    progress: active.progress,
    logs: mediaActiveLogs(),
  })

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(hubTab(page, 'Audio')).toBeVisible()
  await expect(hubTab(page, 'Generate')).toHaveAttribute('aria-selected', 'true')
  await expect(hubTab(page, 'Gallery')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Generate', level: 2 })).toBeVisible()
  await expect(page.locator('#media-preset')).toBeVisible()
  await expect(page.locator('#media-gpu-profile')).toBeVisible()
  await expect(page.locator('[data-testid="gpu-eviction-badge"]')).toContainText(
    'Evicts 1 loaded model',
  )
  await expect(page.locator('[data-testid="gpu-eviction-detail"]')).toContainText('demo-chat')

  const activeCard = page.locator('[data-testid="active-job-card"]')
  await expect(activeCard).toBeVisible()
  await expect(activeCard.locator('[data-testid="stage-pill"]')).toContainText('Denoising')
  await expect(activeCard.locator('.media-run__steps-label')).toContainText('Step 6 of 8')
  await expect(page.locator('[data-testid="connection-state"]')).toContainText(
    'Live updates connected',
  )
  await expect(activeCard.locator('[data-testid="cancel-run"]')).toBeVisible()
  // Run logs are collapsed by default; the live status/progress stays primary.
  const runLogs = activeCard.locator('[data-testid="run-logs"]')
  await expect(runLogs).not.toHaveAttribute('open', '')
  await runLogs.locator('summary').click()
  await expect(runLogs).toHaveAttribute('open', '')

  // The inline gallery is gone from Generate: completed outputs live in the
  // Gallery subtab only.
  await expect(page.getByTestId('media-gallery')).toHaveCount(0)
  await expect(page.locator('.media-card')).toHaveCount(0)
  await hubTab(page, 'Gallery').click()
  await expect(page).toHaveURL(/view=gallery/)
  await expect(page.getByTestId('gallery-unified-grid')).toBeVisible()
  await expect(page.locator('.media-card:not(.media-card--audio)')).toHaveCount(4)
  await expect(page.locator('.media-card--audio')).toHaveCount(2)
  await hubTab(page, 'Generate').click()
  await expect(page).toHaveURL(/view=generate/)
  await expect(activeCard).toBeVisible()

  const horizontalOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1,
  )
  expect(horizontalOverflow).toBe(false)
  await primeFullPage(page)
  await capture(page, 'media-generate-active-dark-1440.png')
  await auditMedia(page, 'media-generate-active-dark-1440')
})

test('a finished generation shows its result inline below the run log', async ({ page }) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'))
  await installWorkspaceApi(page)
  const active = mediaActiveJob()
  await installMediaApi(page, { active, completed: mediaCompletedJobs() })
  await installMediaEventSource(page, {
    job: active,
    progress: active.progress,
    logs: mediaActiveLogs(),
  })

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('[data-testid="active-job-card"]')).toBeVisible()
  await expect(page.locator('[data-testid="run-result"]')).toHaveCount(0)

  const finished = {
    ...active,
    status: 'completed',
    progress: { stage: 'completed', step: null, total_steps: null, elapsed_s: 17.4, message: null },
    progress_json: '{"stage":"completed"}',
    finished_at: new Date().toISOString(),
    artifact_path: `jobs/${active.id}/output.mp4`,
    artifact_url: `/api/media/artifacts/${active.id}`,
    media_meta: {
      duration: 3.04,
      fps: 24,
      has_audio: true,
      audio_sample_rate: 32000,
      width: 864,
      height: 480,
      video_codec: 'h264',
      audio_codec: 'aac',
      mime_type: 'video/mp4',
    },
    media_meta_json: '{}',
  }
  await page.evaluate((job) => {
    window.__mediaEventSources.at(-1)?.emit('done', job)
  }, finished)

  const result = page.locator('[data-testid="run-result"]')
  await expect(result).toBeVisible()
  await expect(page.locator('[data-testid="stage-pill"]')).toContainText('Completed')
  await expect(result.locator('[data-testid="run-result-video"]')).toBeVisible()
  await expect(result.locator('[data-testid="run-result-video"]')).toHaveAttribute('controls', '')
  await expect(result.locator('[data-testid="run-result-video"]')).toHaveAttribute(
    'src',
    `/api/media/artifacts/${active.id}`,
  )
  await expect(result.getByTestId('run-result-download')).toHaveAttribute(
    'href',
    `/api/media/artifacts/${active.id}`,
  )
  const order = await page.evaluate(() => {
    const logs = document.querySelector('[data-testid="run-logs"]')
    const inline = document.querySelector('[data-testid="run-result"]')
    // 4 === Node.DOCUMENT_POSITION_FOLLOWING (numeric keeps the page script lint-clean).
    return Boolean(logs && inline && logs.compareDocumentPosition(inline) & 4)
  })
  expect(order).toBe(true)
  await expect(page.locator('.media-card')).toHaveCount(0)

  await primeFullPage(page)
  await capture(page, 'media-generate-inline-result-dark-1440.png')
  await auditMedia(page, 'media-generate-inline-result-dark-1440')
})

test('Gallery Reuse Params lands on Generate, hydrates references and advanced settings, then submits the exact job', async ({
  page,
}) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'light'))
  await installWorkspaceApi(page)
  const state = await installMediaApi(page, {
    active: null,
    completed: mediaCompletedJobs(),
  })
  await installMediaEventSource(page, { job: null, logs: [] })

  await page.goto('/media?view=gallery')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(hubTab(page, 'Gallery')).toHaveAttribute('aria-selected', 'true')
  await expect(page.locator('.media-card--audio')).toHaveCount(2)
  const cards = page.locator('.media-card:not(.media-card--audio)')
  await expect(cards).toHaveCount(4)

  const first = cards.nth(0)
  await first.getByTestId('gallery-reuse').click()
  await expect(page).toHaveURL(/view=generate/)
  await expect(hubTab(page, 'Generate')).toHaveAttribute('aria-selected', 'true')
  const prompt = page.locator('#media-prompt')
  await expect(prompt).toHaveValue(/A red ceramic teapot/)
  await expect(page.locator('#media-gpu-profile')).toContainText('4× V100 TP4')
  await expect(
    page.getByRole('button', { name: 'Picture 1 insert at prompt cursor' }),
  ).toBeVisible()
  await expect(
    page.getByRole('button', { name: 'Picture 2 insert at prompt cursor' }),
  ).toBeVisible()
  await expect(page.locator('[data-testid="advanced-settings"]')).toHaveAttribute('open', '')
  await expect(page.locator('#media-param-steps')).toHaveValue('12')
  await expect(page.locator('#media-param-duration')).toHaveValue('8')
  await expect(page.locator('[data-testid="composer-notice"]')).toContainText(
    'Loaded Reference Video',
  )

  // Clicking a reference inserts its token at the prompt cursor.
  await page.getByRole('button', { name: 'Picture 1 insert at prompt cursor' }).click()
  await expect(prompt).toHaveValue(/<Picture 1>/)
  await primeFullPage(page)
  await capture(page, 'media-generate-reuse-light-1440.png')

  // Restore the original prompt for a clean submission assertion.
  await prompt.fill('A red ceramic teapot on a sunlit wooden table.')
  await prompt.focus()
  await page.getByTestId('media-submit').click()
  await expect(page.locator('[data-testid="active-job-card"]')).toBeVisible()
  await expect(page.locator('[data-testid="active-job-card"]')).toContainText('Queued')

  await expect.poll(() => state.submitted?.body || null).not.toBeNull()
  const submitted = state.submitted.body
  expect(submitted.preset_id).toBe('demo_video')
  expect(submitted.gpu_profile).toBe('v100_tp4')
  expect(submitted.prompt).toBe('A red ceramic teapot on a sunlit wooden table.')
  expect(submitted.ref_asset_ids).toEqual([MEDIA_REF_ONE, MEDIA_REF_TWO])
  expect(submitted.params).toMatchObject({
    aspect_ratio: '21:9',
    megapixels: 0.75,
    duration: 8,
    steps: 12,
    sol_vae: false,
  })

  await auditMedia(page, 'media-generate-reuse-light-1440')
})

test('Gallery subtab shows one mixed audio and visual grid with playback and deletion', async ({
  page,
}) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'light'))
  await installWorkspaceApi(page)
  const audioResults = mediaAudioResults()
  await installMediaApi(page, {
    active: null,
    completed: mediaCompletedJobs(),
    audioResults,
  })
  await installMediaEventSource(page, { job: null, logs: [] })

  await page.goto('/media?view=gallery')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(hubTab(page, 'Gallery')).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByTestId('gallery-total')).toContainText('6 completed')
  await expect(page.locator('.media-card--audio')).toHaveCount(2)
  await expect(page.locator('.media-card:not(.media-card--audio)')).toHaveCount(4)
  await expect(page.getByTestId('gallery-unified-grid')).toBeVisible()
  await expect(page.locator('[data-testid="gallery-unified-grid"] > li')).toHaveCount(6)
  await expect(page.locator('[data-gallery-kind="audio"]')).toHaveCount(2)
  await expect(page.locator('[data-gallery-kind="visual"]')).toHaveCount(4)
  // Audio and visual outputs share one container, newest first; no type split tabs.
  await expect(page.locator('[data-gallery-kind]').first()).toHaveAttribute(
    'data-gallery-kind',
    'audio',
  )
  await expect(page.locator('[aria-label="Gallery media types"]')).toHaveCount(0)
  await expect(page.getByRole('heading', { name: 'Audio', exact: true, level: 3 })).toHaveCount(0)
  await expect(
    page.getByRole('heading', { name: 'Images & video', exact: true, level: 3 }),
  ).toHaveCount(0)

  const audioCards = page.locator('.media-card--audio')
  const player = audioCards.nth(0).getByTestId('audio-gallery-player')
  await expect(player).toBeVisible()
  await expect(player).toHaveAttribute('controls', '')
  await expect(player).toHaveAttribute('preload', 'metadata')
  await expect(player).toHaveAttribute(
    'src',
    `/api/media/audio-results/${audioResults[0].id}/audio`,
  )
  await expect(audioCards.nth(0)).toContainText('Speech · Demo Voice')
  await expect(audioCards.nth(0)).toContainText('Demo Voice')
  await expect(audioCards.nth(0)).toContainText('Speech')
  await expect(audioCards.nth(0)).toContainText('The quick brown fox')
  await expect(audioCards.nth(0).getByTestId('audio-gallery-download')).toHaveAttribute(
    'download',
    'speech.wav',
  )
  await expect(audioCards.nth(1)).toContainText('Music · Lo-fi sketch')
  await expect(audioCards.nth(1)).toContainText('Music')

  // Visual cards keep their native previews and actions.
  const visualCards = page.locator('.media-card:not(.media-card--audio)')
  await expect(visualCards.nth(0).locator('video')).toHaveAttribute('controls', '')
  await expect(visualCards.nth(0).locator('video')).toHaveAttribute('playsinline', '')
  await expect(visualCards.nth(1).locator('img')).toBeVisible()
  await expect(visualCards.nth(0)).toContainText('5.17s')
  await expect(visualCards.nth(0)).toContainText('32kHz')
  await expect(visualCards.nth(0)).toContainText('4× V100 TP4')
  await expect(visualCards.nth(0)).toContainText('18.2s')
  await expect(visualCards.nth(1)).toContainText('1024×1024')
  await expect(visualCards.nth(0).getByTestId('gallery-download')).toBeVisible()
  await expect(visualCards.nth(0).getByTestId('gallery-reuse')).toBeVisible()
  await expect(visualCards.nth(0).getByTestId('gallery-delete')).toBeVisible()
  await expect(page.locator('[data-testid="gallery-load-more"]')).toHaveCount(0)

  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1,
  )
  expect(overflow).toBe(false)
  await primeFullPage(page)
  await capture(page, 'media-gallery-light-1440.png')
  await auditMedia(page, 'media-gallery-light-1440')

  // Audio results are persisted records and can be removed from the library.
  await audioCards.nth(0).getByTestId('audio-gallery-delete').click()
  const confirm = page.getByRole('button', { name: 'Delete audio', exact: true })
  await expect(confirm).toBeVisible()
  await confirm.click()
  await expect(page.locator('.media-card--audio')).toHaveCount(1)
  await expect(page.getByTestId('gallery-total')).toContainText('5 completed')
})

test('Audio subtab keeps the Audio workspace and /audio deep links redirect into the Media hub', async ({
  page,
}) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'))
  await installWorkspaceApi(page, { audio: true })
  await installEmptyEvents(page)
  await page.route('**/api/models/param-registry*', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        request_defaults_key: 'speech_defaults',
        workspace_request_fields: [
          {
            key: 'text',
            label: 'Text',
            type: 'textarea',
            nested: false,
            required: true,
            default: 'The quick brown fox jumps over the lazy dog.',
          },
          {
            key: 'language',
            label: 'Language',
            type: 'string',
            nested: false,
            default: 'en',
          },
        ],
      }),
    }),
  )

  await page.goto('/audio?model=speech-model&tab=task')
  await hideDevLicenseBanner(page)
  await expect(page).toHaveURL(/\/media\?.*view=audio/)
  await expect(page).toHaveURL(/model=speech-model/)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(hubTab(page, 'Audio')).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByRole('heading', { name: 'Audio', exact: true, level: 2 })).toBeVisible()
  await expect(page.getByRole('combobox', { name: 'Audio model', exact: true })).toBeVisible()
  await expect(page.getByRole('tab', { name: 'Run task', exact: true })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Run task' })).toBeVisible()
  await expect(page.locator('#audio-task-text')).toHaveValue(/quick brown fox/)
  await expect(page.getByRole('button', { name: 'Run task', exact: true })).toBeEnabled()
  await expect(page.getByText(/schema mismatch/i)).toHaveCount(0)

  await primeFullPage(page)
  await capture(page, 'media-audio-tab-dark-1440.png')
  await auditMedia(page, 'media-audio-tab-dark-1440')
})

test('mobile 390px layout stacks composer, active run and gallery without overflow', async ({
  page,
}) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'))
  await installWorkspaceApi(page)
  const active = mediaActiveJob()
  await installMediaApi(page, { active, completed: mediaCompletedJobs() })
  await installMediaEventSource(page, {
    job: active,
    progress: active.progress,
    logs: mediaActiveLogs(),
  })

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(hubTab(page, 'Audio')).toBeVisible()
  await expect(hubTab(page, 'Generate')).toHaveAttribute('aria-selected', 'true')
  await expect(page.locator('[data-testid="active-job-card"]')).toBeVisible()
  const layout = await page.evaluate(() => {
    const composer = document
      .querySelector('[data-testid="media-composer"]')
      .getBoundingClientRect()
    const runs = document.querySelector('.media-column--runs').getBoundingClientRect()
    return {
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      stacked: runs.top >= composer.bottom - 1,
    }
  })
  expect(layout.scrollWidth).toBeLessThanOrEqual(layout.innerWidth + 1)
  expect(layout.stacked).toBe(true)
  await capture(page, 'media-active-dark-390.png', { fullPage: false })
  await page.locator('[data-testid="active-run"]').scrollIntoViewIfNeeded()
  await page.evaluate(() => window.scrollBy(0, -84))
  await expect(page.locator('[data-testid="active-job-card"]')).toBeVisible()
  await capture(page, 'media-active-run-dark-390.png', { fullPage: false })

  await hubTab(page, 'Gallery').click()
  await expect(page).toHaveURL(/view=gallery/)
  await expect(page.locator('.media-card--audio')).toHaveCount(2)
  await expect(page.locator('.media-card:not(.media-card--audio)').first()).toBeVisible()
  const galleryOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1,
  )
  expect(galleryOverflow).toBe(false)
  await page.locator('[data-testid="media-gallery-view"]').scrollIntoViewIfNeeded()
  await page.evaluate(() => window.scrollBy(0, -84))
  await capture(page, 'media-gallery-dark-390.png', { fullPage: false })
})

test('manifest-driven image mode hides the reference dropzone and swaps advanced fields', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 })
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'))
  await installWorkspaceApi(page)
  await installMediaApi(page, { active: null, completed: mediaCompletedJobs() })
  await installMediaEventSource(page, { job: null, logs: [] })

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('#media-preset')).toContainText('Reference Video · Turbo 8')
  await expect(page.getByTestId('reference-dropzone')).toBeVisible()
  await page.getByRole('tab', { name: 'Image', exact: true }).click()
  await expect(page.locator('#media-preset')).toContainText('Reference Image · Six Step')
  await expect(page.getByTestId('reference-dropzone')).toHaveCount(0)
  await page.locator('[data-testid="advanced-settings"] summary').click()
  await expect(page.locator('#media-param-size')).toBeVisible()
  await expect(page.locator('#media-param-seed')).toHaveValue('42')
  await expect(page.locator('#media-param-steps')).toHaveCount(0)
  await expect(page.getByText('1024x1024').first()).toBeVisible()
  // Gallery is a separate subtab, so the Generate view never duplicates cards.
  await expect(page.locator('.media-card')).toHaveCount(0)
})

test('eviction badge and stage progress update after changing GPU profile', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 })
  await installWorkspaceApi(page)
  await installMediaApi(page, { active: null, completed: [] })
  await installMediaEventSource(page, { job: null, logs: [] })
  await page.goto('/media')
  await expect(page.locator('[data-testid="gpu-eviction-badge"]')).toContainText('Evicts 1')
  await page.locator('#media-gpu-profile').click()
  await page.getByRole('option', { name: '2× V100 TP2' }).click()
  await expect(page.locator('[data-testid="gpu-eviction-badge"]')).toContainText('GPUs available')
  await expect(page.locator('[data-testid="gpu-eviction-detail"]')).toContainText(
    'No loaded models will be evicted',
  )
  // The completed-video fixture id must not be confused with the active id.
  expect(MEDIA_COMPLETED_VIDEO_ID).not.toBe(mediaActiveJob().id)
})
