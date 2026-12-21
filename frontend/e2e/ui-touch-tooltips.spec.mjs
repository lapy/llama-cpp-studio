import { expect, test } from '@playwright/test'
import { installWorkspaceApi } from './fixtures/workspace.mjs'

test.use({ hasTouch: true })

test('first tap pins a tooltip without activating its control, second tap activates', async ({
  page,
}) => {
  await installWorkspaceApi(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/models')
  const configure = page.getByRole('button', { name: 'Configure Demo', exact: true })
  await expect(configure).toBeVisible()
  await expect(page.locator('.library-toolbar')).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(100)
  const box = await configure.boundingBox()
  const point = [Math.round(box.x + box.width / 2), Math.round(box.y + box.height / 2)]

  await page.touchscreen.tap(...point)
  await expect(page.getByRole('tooltip')).toContainText('Configure')
  expect(new URL(page.url()).pathname).toBe('/models')

  const title = await page.locator('.model-library .page-title').boundingBox()
  await page.touchscreen.tap(
    Math.round(title.x + title.width / 2),
    Math.round(title.y + title.height / 2),
  )
  await expect(page.getByRole('tooltip')).toBeHidden()

  await page.touchscreen.tap(...point)
  await expect(page.getByRole('tooltip')).toContainText('Configure')
  await page.touchscreen.tap(...point)
  await expect(page.getByRole('tooltip')).toBeHidden()
  await expect(page).toHaveURL(/\/models\/demo-model\/config$/)
})
