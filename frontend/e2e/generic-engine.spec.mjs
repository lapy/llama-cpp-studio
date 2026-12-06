import { expect, test } from '@playwright/test'

import { installWorkspaceApi } from './fixtures/workspace.mjs'

test('a migrated engine renders one generic card and management dialog', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  await page.goto('/engines')

  await expect(page.getByRole('heading', { name: 'Engines', exact: true })).toBeVisible()

  // The descriptor is the only source: LMDeploy has no pinned card anymore.
  const card = page.locator('.generic-engine-panel .engine-card', { hasText: 'LMDeploy' })
  await expect(card).toBeVisible()
  await expect(card).toHaveAttribute('aria-haspopup', 'dialog')

  await card.click()

  const dialog = page.getByRole('dialog')
  await expect(dialog).toBeVisible()
  await expect(dialog.getByRole('heading', { name: 'LMDeploy' })).toBeVisible()
  await expect(dialog.locator('.engine-active-status').getByText('Not installed')).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Install release' })).toBeVisible()
  await expect(dialog.getByText('No versions yet', { exact: false })).toBeVisible()

  // The generic dialog is a single surface: no legacy venv dialog body exists.
  await expect(page.locator('.engine-modal-body')).toHaveCount(0)

  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(card).toBeFocused()
})

test('a native CMake engine exposes build actions and native copy', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  await page.goto('/engines')

  const card = page.getByRole('button', { name: /^llama\.cpp / })
  await expect(card).toBeVisible()
  await card.click()

  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('heading', { name: 'llama.cpp' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Build latest' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Build from source' })).toBeVisible()
  // Native engines build locally; there is no release install or engine remove.
  await expect(dialog.getByRole('button', { name: 'Install release' })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Remove engine' })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Scan parameters' })).toBeVisible()

  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(card).toBeFocused()
})

test('the audio engine uses the generic CMake surface', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  await page.goto('/engines')

  const card = page.getByRole('button', { name: /^audio\.cpp / })
  await expect(card).toBeVisible()
  await card.click()

  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('heading', { name: 'audio.cpp' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Build latest' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Build from source' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Build options' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Scan parameters' })).toBeVisible()
  // audio.cpp has no binary verify probe and no engine-wide remove.
  await expect(dialog.getByRole('button', { name: /^Verify / })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Remove engine' })).toHaveCount(0)

  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(card).toBeFocused()
})

test('a release-only engine exposes only the verbs it serves', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  await page.goto('/engines')

  const card = page.locator('.generic-engine-panel .engine-card', {
    hasText: 'Unsloth llama.cpp',
  })
  await expect(card).toBeVisible()
  await card.click()

  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('heading', { name: 'Unsloth llama.cpp' })).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Install release' })).toBeVisible()
  await expect(dialog.getByText('published release only', { exact: false })).toBeVisible()
  // No installer-backed status/settings/source/remove surfaces are offered.
  await expect(dialog.getByRole('button', { name: 'Settings' })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'From source' })).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Remove engine' })).toHaveCount(0)

  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(card).toBeFocused()
})
