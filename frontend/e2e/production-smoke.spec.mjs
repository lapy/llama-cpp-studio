import { expect, test } from '@playwright/test'
import { installWorkspaceApi } from './fixtures/workspace.mjs'

test('production build serves engine logos and keeps hardware polling clean', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  await page.goto('/engines')
  const cards = page.locator('.engine-card')
  await expect(cards.first()).toBeVisible()
  const logos = cards.locator('img')
  await expect(logos).toHaveCount(3)
  const sources = await logos.evaluateAll((images) =>
    images.map((image) => ({
      src: image.getAttribute('src'),
      loaded: image.complete && image.naturalWidth > 0,
    })),
  )
  expect(sources.every((logo) => logo.loaded && logo.src)).toBe(true)
  expect(
    sources.every(
      (logo) => logo.src.startsWith('/assets/') || logo.src.startsWith('data:image/svg+xml'),
    ),
  ).toBe(true)

  await page.goto('/system#hardware')
  const hardware = page.locator('#hardware')
  await expect(hardware).toBeVisible()
  let sawPollingError = false
  for (let sample = 0; sample < 32; sample += 1) {
    await page.waitForTimeout(250)
    if (await hardware.getByText('Hardware polling failed').count()) {
      sawPollingError = true
      break
    }
  }
  expect(sawPollingError).toBe(false)
  await expect(hardware).not.toContainText('Hardware polling failed')
})
