import { expect, test } from '@playwright/test'
import { installWorkspaceApi } from './fixtures/workspace.mjs'

test.use({ hasTouch: true })

test('first tap on an actionable tooltip control activates it instead of pinning the tooltip', async ({
  page,
}) => {
  await installWorkspaceApi(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/models')
  const configure = page.getByRole('button', { name: 'Configure Demo', exact: true })
  await expect(configure).toBeVisible()
  await expect(page.locator('.library-toolbar')).toBeVisible()
  await page.evaluate(() => document.fonts.ready)

  await configure.tap()

  await expect(page).toHaveURL(/\/models\/demo-model\/config$/)
})

test('informational tooltips still pin on first tap and dismiss outside', async ({ page }) => {
  await installWorkspaceApi(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/models/demo-model/config#launch')
  const info = page.getByRole('img', { name: 'About custom arguments' })
  await expect(info).toBeVisible()
  await page.waitForLoadState('networkidle')
  await page.evaluate(() => document.fonts.ready)
  await info.evaluate((element) => element.scrollIntoView({ block: 'center' }))
  await page.waitForTimeout(100)

  await info.tap()
  await expect(page.getByRole('tooltip')).toContainText(
    'Raw CLI flags appended to the server command.',
  )
  expect(page.url()).toContain('#launch')

  await page.locator('#config-launch-custom-arguments-title').tap()
  await expect(page.getByRole('tooltip')).toBeHidden()
})

test('Save handles the first tap directly from a dirty textarea', async ({ page }) => {
  await installWorkspaceApi(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/models/demo-model/config#launch')
  const textarea = page.getByRole('textbox', { name: 'Custom arguments' })
  await expect(textarea).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  await textarea.fill('--seed 42')
  const save = page.getByRole('button', { name: 'Save changes' })
  await expect(save).toBeEnabled()

  const saved = page.waitForResponse(
    (response) =>
      response.request().method() === 'PUT' &&
      response.url().includes('/api/models/demo-model/config'),
    { timeout: 3000 },
  )
  await save.tap()

  expect((await saved).status()).toBe(200)
  await expect(
    page.getByText('Saved. Use Apply settings when you want the model to use these changes.'),
  ).toBeVisible()
  await expect(textarea).not.toBeFocused()
})
