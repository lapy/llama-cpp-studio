import { expect, test } from '@playwright/test'
import { installWorkspaceApi } from './fixtures/workspace.mjs'

test('v1 generic audio contract renders the upstream task surface', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  await page.goto('/audio')

  await expect(page.locator('main h1').first()).toBeVisible()
  await expect(page.getByText(/schema mismatch/i)).toHaveCount(0)
  await expect(page.getByRole('tab', { name: 'Run task' })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Run task' })).toBeVisible()
  await expect(page.locator('#audio-speech-text')).toHaveCount(0)

  await page.goto('/models/speech-model/config')
  await expect(page.locator('main h1').first()).toBeVisible()
  await expect(page.getByText(/schema mismatch/i)).toHaveCount(0)
})
