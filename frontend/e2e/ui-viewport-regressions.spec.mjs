import { expect, test } from '@playwright/test'
import { installWorkspaceApi } from './fixtures/workspace.mjs'

async function rect(locator) {
  const box = await locator.boundingBox()
  expect(box, 'element should have a layout box').toBeTruthy()
  return box
}

async function documentWidth(page) {
  return page.evaluate(() => document.documentElement.scrollWidth)
}

test('model cards keep every action inside the card and use one consistent chip language', async ({
  page,
}) => {
  await installWorkspaceApi(page)

  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/models')
    await expect(page.locator('.library-toolbar')).toBeVisible()
    await page.evaluate(() => document.fonts.ready)
    await page.waitForTimeout(100)
    const cards = page.locator('.model-group')
    await expect(cards).toHaveCount(2)
    if (width <= 390) {
      const title = await rect(page.locator('.model-library .page-title'))
      const refresh = await rect(page.getByRole('button', { name: 'Refresh models' }))
      const add = await rect(page.getByRole('button', { name: 'Add model', exact: true }))
      expect(Math.max(refresh.y, add.y)).toBeLessThan(title.y + title.height + 12)
      expect(add.width).toBeLessThanOrEqual(60)
      expect(await documentWidth(page)).toBeLessThanOrEqual(width)
    }

    for (const card of await cards.all()) {
      const bounds = await rect(card)
      await expect(card.locator('.model-actions')).toBeVisible()
      const primary = card.locator('.model-actions__primary')
      if (await primary.isVisible()) {
        const box = await rect(primary)
        expect(box.x).toBeGreaterThanOrEqual(bounds.x - 1)
        expect(box.x + box.width).toBeLessThanOrEqual(bounds.x + bounds.width + 1)
        expect(
          box.y + box.height,
          `${width}px card should contain its primary action`,
        ).toBeLessThanOrEqual(bounds.y + bounds.height + 1)
      } else {
        // On phones Connect moves into More; it must still be reachable there.
        expect(width).toBeLessThanOrEqual(900)
        await card.locator('.model-actions__menu > summary').click()
        await expect(card.locator('.model-actions__connect-menu')).toBeVisible()
        await expect(card.locator('.model-actions__connect-menu')).toContainText('Connect')
        await card.locator('.model-actions__menu > summary').click()
      }

      const chips = card.locator('.model-actions__secondary .model-actions__chip')
      await expect(chips).toHaveCount(3)
      const chipInfo = await chips.evaluateAll((elements) =>
        elements.map((element) => {
          const style = window.getComputedStyle(element)
          const box = element.getBoundingClientRect()
          return {
            height: Math.round(box.height),
            width: Math.round(box.width),
            icon: Boolean(element.querySelector('.pi')),
            color: style.color,
          }
        }),
      )
      expect(new Set(chipInfo.map((chip) => chip.height)).size).toBe(1)
      expect(chipInfo[0].height).toBeGreaterThanOrEqual(44)
      expect(new Set(chipInfo.map((chip) => chip.width)).size).toBe(1)
      expect(chipInfo.every((chip) => chip.icon)).toBe(true)
      expect(new Set(chipInfo.map((chip) => chip.color)).size).toBeGreaterThan(1)
    }
  }
})

test('model list reads as aligned runtime, status, size and action columns', async ({ page }) => {
  await installWorkspaceApi(page)

  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({ width, height: 1000 })
    await page.goto('/models?layout=list')
    const table = page.getByRole('table', { name: 'Model library' })
    await expect(table).toBeVisible()
    await expect(table.locator('.library-list__row')).toHaveCount(2)

    if (width === 1440) {
      await expect(table.locator('thead th')).toHaveText([
        'Model',
        'Runtime',
        'Status',
        'Size',
        'Actions',
      ])
      const headingAlign = await table
        .locator('thead th')
        .evaluateAll((heads) =>
          heads.slice(-2).map((head) => window.getComputedStyle(head).textAlign),
        )
      expect(headingAlign).toEqual(['right', 'left'])
    }

    const primaryButtons = table.locator('.library-list__actions .model-actions__primary')
    await expect(primaryButtons).toHaveCount(2)
    const primaryWidths = await primaryButtons.evaluateAll((buttons) =>
      buttons.map((button) => Math.round(button.getBoundingClientRect().width)),
    )
    expect(new Set(primaryWidths).size).toBe(1)

    const firstRow = table.locator('.library-list__row').first()
    await expect(firstRow.locator('.library-list__runtime')).toContainText('llama.cpp')
    await expect(firstRow.locator('.library-list__runtime')).toContainText('GGUF')
    await expect(firstRow.locator('.library-list__state .p-tag')).toContainText('Running')

    for (const row of await table.locator('.library-list__row').all()) {
      const size = await rect(row.locator('.library-list__size'))
      const actions = await rect(row.locator('.library-list__actions'))
      if (width > 1100) expect(size.x + size.width).toBeLessThanOrEqual(actions.x + 1)
      else expect(size.y + size.height).toBeLessThanOrEqual(actions.y + 1)

      if (width <= 390) {
        const state = await rect(row.locator('.library-list__state'))
        expect(state.y).toBeLessThan(actions.y)
        expect(state.x).toBeGreaterThan((await rect(row.locator('.library-list__model'))).x)
      }
    }

    expect(await documentWidth(page)).toBeLessThanOrEqual(width)
  }
})

test('model list actions menu opens below the row controls without being clipped', async ({
  page,
}) => {
  await installWorkspaceApi(page)

  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({ width, height: 1000 })
    await page.goto('/models?layout=list')
    await expect(page.getByRole('table', { name: 'Model library' })).toBeVisible()
    await page.evaluate(() => document.fonts.ready)
    const rows = page.locator('.library-list__row')
    await expect(rows).toHaveCount(2)
    for (const row of await rows.all()) {
      const summary = row.locator('.model-actions__menu > summary')
      await summary.click()
      const panel = row.locator('.model-actions__menu-panel')
      await expect(panel).toBeVisible()
      const geometry = await panel.evaluate((element) => {
        const box = element.getBoundingClientRect()
        const hit = (node) => {
          const bounds = node.getBoundingClientRect()
          const target = document.elementFromPoint(
            bounds.left + bounds.width / 2,
            bounds.top + bounds.height / 2,
          )
          return Boolean(target && (target === node || node.contains(target)))
        }
        return {
          box: { x: box.x, y: box.y, width: box.width, height: box.height, bottom: box.bottom },
          panelHit: hit(element),
          buttons: [...element.querySelectorAll('button')]
            .filter((button) => button.getClientRects().length > 0)
            .map((button) => ({
              text: button.textContent.trim(),
              hit: hit(button),
            })),
        }
      })
      const controls = await row
        .locator('.model-actions__primary, .model-actions__secondary .model-actions__chip')
        .evaluateAll((elements) =>
          elements.map((element) => {
            const box = element.getBoundingClientRect()
            return { bottom: box.bottom }
          }),
        )
      expect(
        geometry.box.y,
        `${width}px menu should open below the row controls instead of covering them`,
      ).toBeGreaterThanOrEqual(Math.max(...controls.map((control) => control.bottom)) - 1)
      expect(geometry.box.x).toBeGreaterThanOrEqual(0)
      expect(geometry.box.x + geometry.box.width).toBeLessThanOrEqual(width)
      expect(await documentWidth(page)).toBeLessThanOrEqual(width)
      expect(geometry.panelHit).toBe(true)
      expect(geometry.buttons.length).toBeGreaterThan(0)
      expect(geometry.buttons.every((button) => button.hit)).toBe(true)
      await summary.click()
      await expect(panel).toBeHidden()
    }
  }
})

test('model search results and pagination fit at 320px', async ({ page }) => {
  await installWorkspaceApi(page, { audio: true })
  const result = {
    id: 'huggingface:org/model:gguf',
    provider: 'huggingface',
    provider_item_id: 'org/model:gguf',
    display_name: 'A Very Long Descriptive Model Name for Understanding Overflow and Wrapping',
    artifact_format: 'gguf',
    family: 'qwen3',
    tasks: ['text-generation', 'image-text-to-text'],
    features: ['multimodal', 'mtp', 'dflash'],
    gated: false,
    compatible_engines: [],
    input_modalities: ['text'],
    output_modalities: ['text'],
    metadata: {
      pipeline_tag: 'text-generation',
      downloads: 50000,
      likes: 1200,
      raw: { author: 'org', downloads: 50000, likes: 1200, quantizations: {} },
    },
    install_variants: [
      {
        id: 'Q4_K_M',
        label: 'Q4_K_M',
        method: 'direct',
        installable: true,
        files: ['model-Q4_K_M.gguf'],
        size_bytes: 100,
        quantization: 'Q4_K_M',
      },
    ],
  }
  await page.route('**/api/model-catalog/search*', (route) =>
    route.fulfill({
      json: {
        items: [result],
        total: 57,
        page: 1,
        has_more: true,
        facets: {},
        provider_status: {},
      },
    }),
  )
  await page.setViewportSize({ width: 320, height: 900 })
  await page.goto('/search?q=model')

  const card = page.locator('.catalog-card').first()
  await expect(card).toBeVisible()
  const cardBox = await rect(card)
  const tagBox = await rect(card.locator('.result-name__tags'))
  expect(tagBox.x).toBeGreaterThanOrEqual(cardBox.x)
  expect(tagBox.x + tagBox.width).toBeLessThanOrEqual(cardBox.x + cardBox.width + 1)
  expect(await documentWidth(page)).toBeLessThanOrEqual(320)

  for (const name of ['Previous', 'Next']) {
    const button = page.getByRole('button', { name, exact: true })
    await expect(button).toBeVisible()
    expect(
      await button.evaluate((element) => element.scrollWidth <= element.clientWidth),
      `${name} should not have clipped label text`,
    ).toBe(true)
  }
})

test('engine cards use bundled upstream brand marks and keep the audio fallback', async ({
  page,
}) => {
  await installWorkspaceApi(page, { audio: true })
  await page.setViewportSize({ width: 1440, height: 900 })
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
  expect(sources.every((logo) => logo.src)).toBe(true)
  expect(sources.every((logo) => logo.loaded)).toBe(true)
  await expect(page.locator('.engine-card .engine-mark--audio')).toHaveText('A')
})

test('proxy tabs stay visible on phones and short windows use page scrolling', async ({ page }) => {
  await installWorkspaceApi(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/proxy?tab=settings')

  const tabs = page.getByRole('tab')
  await expect(tabs).toHaveCount(5)
  for (const tab of await tabs.all()) {
    const box = await rect(tab)
    expect(box.x).toBeGreaterThanOrEqual(0)
    expect(box.x + box.width).toBeLessThanOrEqual(390)
  }
  await expect(page.getByRole('tab', { name: /Settings & routing/ })).toHaveAttribute(
    'aria-selected',
    'true',
  )

  await page.setViewportSize({ width: 320, height: 568 })
  await page.goto('/proxy?tab=settings')
  await expect(page.getByRole('heading', { name: 'Serving limits' })).toBeAttached()
  const panel = page.locator('.proxy-panels')
  await expect(panel).toBeVisible()
  expect(await panel.evaluate((element) => window.getComputedStyle(element).overflowY)).not.toBe(
    'auto',
  )
  expect(
    await panel.evaluate((element) => element.scrollHeight - element.clientHeight),
  ).toBeLessThan(40)
  expect(await page.evaluate(() => document.documentElement.scrollHeight)).toBeGreaterThan(568)
  expect(await page.evaluate(() => window.scrollY)).toBe(0)
  await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
  expect(await page.evaluate(() => window.scrollY)).toBeGreaterThan(0)
})

test('presets and more-actions popovers open inside the viewport', async ({ page }) => {
  await installWorkspaceApi(page)

  for (const width of [768, 390]) {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/models')
    await expect(page.locator('.library-toolbar')).toBeVisible()
    if (width <= 640) await page.getByRole('button', { name: /^Filters/ }).click()
    await page.locator('.library-presets__toggle').click()
    const panel = await rect(page.locator('.library-presets__panel'))
    expect(panel.x).toBeGreaterThanOrEqual(0)
    expect(panel.x + panel.width).toBeLessThanOrEqual(width)
    expect(await documentWidth(page)).toBeLessThanOrEqual(width)
  }

  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/models/demo-model/config')
    await page.locator('.config-secondary-actions summary').click()
    const menu = await rect(page.locator('.config-secondary-actions__menu'))
    expect(menu.x).toBeGreaterThanOrEqual(0)
    expect(menu.x + menu.width).toBeLessThanOrEqual(width)
    expect(await documentWidth(page)).toBeLessThanOrEqual(width)
  }
})

test('dense filter bars use matching control heights and shapes', async ({ page }) => {
  await installWorkspaceApi(page)

  for (const width of [1440, 1024, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/models')
    await expect(page.locator('.library-toolbar')).toBeVisible()
    await page.evaluate(() => document.fonts.ready)
    await page.waitForTimeout(100)
    const bar = await rect(page.locator('.library-toolbar'))
    expect(bar.height).toBeLessThanOrEqual(width <= 640 ? 70 : 60)
    if (width <= 640) {
      const rowTops = await Promise.all([
        rect(page.locator('#library-search')),
        rect(page.getByRole('button', { name: /^Filters/ })),
        rect(page.getByRole('button', { name: 'Cards', exact: true })),
      ])
      expect(
        Math.max(...rowTops.map((box) => box.y)) - Math.min(...rowTops.map((box) => box.y)),
      ).toBeLessThanOrEqual(2)
      await expect(page.locator('.library-toolbar__select')).toBeHidden()
      await page.getByRole('button', { name: /^Filters/ }).click()
      await expect(page.locator('.library-toolbar__select')).toBeVisible()
      await expect(page.locator('.library-presets__toggle')).toBeVisible()
    } else {
      const desktopRow = await Promise.all([
        rect(page.locator('#library-search')),
        rect(page.locator('.library-toolbar__select')),
        rect(page.getByRole('button', { name: /^Filters/ })),
        rect(page.locator('.library-presets__toggle')),
        rect(page.getByRole('button', { name: 'Cards', exact: true })),
      ])
      expect(
        Math.max(...desktopRow.map((box) => box.y)) - Math.min(...desktopRow.map((box) => box.y)),
        `${width}px desktop library toolbar should stay one row`,
      ).toBeLessThanOrEqual(2)
    }
    const controls = await page.evaluate(() => {
      const selectors = [
        '.library-toolbar .p-button',
        '.library-presets__toggle',
        '#library-search',
        '.library-toolbar__select',
      ]
      return selectors.flatMap((selector) =>
        [...document.querySelectorAll(selector)]
          .filter((element) => element.getClientRects().length > 0)
          .map((element) => {
            const style = window.getComputedStyle(element)
            return {
              selector,
              height: Math.round(element.getBoundingClientRect().height),
              radius: style.borderTopLeftRadius,
            }
          }),
      )
    })
    expect(
      new Set(controls.map((control) => control.height)).size,
      `${width}px controls: ${JSON.stringify(controls)}`,
    ).toBe(1)
    expect(controls[0].height).toBe(width <= 640 ? 44 : 34)
    expect(new Set(controls.map((control) => control.radius)).size).toBe(1)
  }

  await page.setViewportSize({ width: 390, height: 900 })
  await page.goto('/search')
  await expect(page.locator('.search-bar')).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(100)
  await page.getByRole('button', { name: /^Filters/ }).click()
  const heights = await page.evaluate(() =>
    [
      '#catalog-search-query',
      '.search-bar .p-select',
      '.search-bar .page-toolbar__actions .p-button',
    ].flatMap((selector) =>
      [...document.querySelectorAll(selector)].map((element) =>
        Math.round(element.getBoundingClientRect().height),
      ),
    ),
  )
  expect(heights.length).toBeGreaterThanOrEqual(4)
  expect(new Set(heights).size).toBe(1)
})

test('proxy request filters collapse to one line on phones and expand on demand', async ({
  page,
}) => {
  await installWorkspaceApi(page)
  await page.setViewportSize({ width: 390, height: 900 })
  await page.goto('/proxy?tab=requests')
  const bar = page.locator('.request-filters__bar')
  await expect(bar).toBeVisible()
  expect((await rect(bar)).height).toBeLessThanOrEqual(90)
  const rowTops = await Promise.all([
    rect(page.locator('#request-filter-search')),
    rect(bar.getByRole('button', { name: 'Filters', exact: true })),
    rect(bar.getByRole('button', { name: 'Apply', exact: true })),
  ])
  expect(
    Math.max(...rowTops.map((box) => box.y)) - Math.min(...rowTops.map((box) => box.y)),
  ).toBeLessThanOrEqual(2)
  await expect(bar.locator('.page-toolbar__group')).toBeHidden()

  await page.getByRole('button', { name: 'Filters', exact: true }).click()
  await expect(bar.locator('.page-toolbar__group')).toBeVisible()
  await expect(page.locator('#request-filter-model')).toBeVisible()
  await page.getByRole('button', { name: 'Hide filters', exact: true }).click()
  await expect(bar.locator('.page-toolbar__group')).toBeHidden()
})

test('routed page headers keep their actions on the title row at phone widths', async ({
  page,
}) => {
  await installWorkspaceApi(page, { audio: true })
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    for (const path of [
      '/models',
      '/search',
      '/audio',
      '/engines',
      '/proxy',
      '/models/demo-model/config',
    ]) {
      await page.goto(path)
      await expect(page.locator('main h1').first()).toBeVisible()
      await page.waitForTimeout(300)
      const header = page.locator('main .page-header').first()
      const title = await rect(header.locator('.page-title').first())
      const actions = header.locator('.page-header__actions .p-button')
      for (const action of await actions.all()) {
        if (!(await action.isVisible())) continue
        const box = await rect(action)
        expect(box.y, `${path} at ${width}px should keep its action on the title row`).toBeLessThan(
          title.y + title.height + 16,
        )
      }
      expect(await documentWidth(page)).toBeLessThanOrEqual(width)
    }
  }
})

test('audio reserves a result area on desktop but not an extra mobile section', async ({
  page,
}) => {
  await installWorkspaceApi(page, { audio: true })
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/audio')
  const placeholder = page.locator('.audio-result-placeholder')
  await expect(placeholder).toBeVisible()
  await expect(placeholder).toContainText('Generated audio and text will appear here')

  await page.setViewportSize({ width: 390, height: 844 })
  await expect(placeholder).toBeHidden()
})
