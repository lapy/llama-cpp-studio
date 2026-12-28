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
  MEDIA_COMPLETED_VIDEO_ID,
  MEDIA_REF_ONE,
  MEDIA_REF_TWO,
} from './fixtures/media.mjs'

const REVIEW_DIR = fileURLToPath(new URL('../../docs/ui-review', import.meta.url))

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

test('desktop media workspace shows live run, eviction badge and gallery', async ({
  page,
}, testInfo) => {
  test.setTimeout(120_000)
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'dark'))
  await installWorkspaceApi(page)
  const active = mediaActiveJob()
  const completed = mediaCompletedJobs()
  await installMediaApi(page, { active, completed })
  await installMediaEventSource(page, {
    job: active,
    progress: active.progress,
    logs: mediaActiveLogs(),
  })

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(page.getByRole('tab', { name: 'Video', exact: true })).toBeVisible()
  await expect(page.getByRole('tab', { name: 'Image', exact: true })).toBeVisible()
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
  await expect(activeCard.getByText('denoise step 6/8 · 1.74s')).toBeVisible()
  await expect(activeCard.locator('[data-testid="cancel-run"]')).toBeVisible()
  await expect(activeCard.locator('[data-testid="run-logs"]')).toHaveAttribute('open', '')

  const cards = page.locator('.media-card')
  await expect(cards).toHaveCount(4)
  await expect(cards.nth(0).locator('video')).toHaveAttribute('controls', '')
  await expect(cards.nth(0).locator('video')).toHaveAttribute('playsinline', '')
  await expect(cards.nth(1).locator('img')).toBeVisible()
  await expect(cards.nth(0)).toContainText('5.17s')
  await expect(cards.nth(0)).toContainText('32kHz')
  await expect(cards.nth(0)).toContainText('4× V100 TP4')
  await expect(cards.nth(0)).toContainText('18.2s')
  await expect(cards.nth(1)).toContainText('1024×1024')
  await expect(cards.nth(0).getByTestId('gallery-download')).toBeVisible()
  await expect(cards.nth(0).getByTestId('gallery-reuse')).toBeVisible()
  await expect(cards.nth(0).getByTestId('gallery-delete')).toBeVisible()
  // Four fixture jobs exist and all are loaded, so no "Load more" control appears.
  await expect(page.locator('[data-testid="gallery-load-more"]')).toHaveCount(0)

  const horizontalOverflow = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1,
  )
  expect(horizontalOverflow).toBe(false)
  await primeFullPage(page)
  await capture(page, 'media-active-dark-1440.png')
  await auditMedia(page, 'media-active-dark-1440')
})

test('reuse params hydrates references and advanced settings, then submits the exact job', async ({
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

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(page.getByText('No active run')).toBeVisible()
  const cards = page.locator('.media-card')
  await expect(cards).toHaveCount(4)

  const first = cards.nth(0)
  await first.getByTestId('gallery-reuse').click()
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
  await capture(page, 'media-reuse-light-1440.png')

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

  await auditMedia(page, 'media-reuse-light-1440')
})

test('gallery-only desktop view remains readable in light theme', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1050 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.addInitScript(() => localStorage.setItem('theme', 'light'))
  await installWorkspaceApi(page)
  await installMediaApi(page, { active: null, completed: mediaCompletedJobs() })
  await installMediaEventSource(page, { job: null, logs: [] })

  await page.goto('/media')
  await hideDevLicenseBanner(page)
  await expect(page.locator('main h1').first()).toContainText('Media')
  await expect(page.getByText('No active run')).toBeVisible()
  await expect(page.locator('.media-card')).toHaveCount(4)
  await expect(page.locator('[data-testid="gpu-eviction-badge"]')).toContainText('Evicts 1')
  await primeFullPage(page)
  await capture(page, 'media-gallery-light-1440.png')
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth + 1,
  )
  expect(overflow).toBe(false)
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
  await expect(page.locator('[data-testid="active-job-card"]')).toBeVisible()
  await expect(page.locator('.media-card').first()).toBeVisible()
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
  await page.locator('[data-testid="media-gallery"]').scrollIntoViewIfNeeded()
  await page.evaluate(() => window.scrollBy(0, -84))
  await capture(page, 'media-gallery-dark-390.png', { fullPage: false })
  await expect(page.locator('.media-card').first()).toBeVisible()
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
  const jobCount = await page.locator('.media-card').count()
  expect(jobCount).toBe(4)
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
