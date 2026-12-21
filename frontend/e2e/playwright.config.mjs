import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { defineConfig } from '@playwright/test'

const frontend = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

export default defineConfig({
  testDir: path.dirname(fileURLToPath(import.meta.url)),
  testMatch: /.*\.spec\.mjs/,
  testIgnore: /production-smoke\.spec\.mjs/,
  timeout: 90_000,
  expect: { timeout: 20_000 },
  projects: [
    { name: 'chromium', use: { browserName: 'chromium' } },
    { name: 'firefox', use: { browserName: 'firefox' } },
    { name: 'webkit', use: { browserName: 'webkit' } },
  ],
  fullyParallel: true,
  // CI: parallelize independent browser journeys; local: keep a single worker
  // unless explicitly overridden while debugging.
  workers: process.env.CI ? 4 : 1,
  // A few async navigation journeys fail intermittently on CI without a local
  // repro (the Vite dev server warms its module graph while four workers run).
  // One retry absorbs that race; local runs stay strict.
  retries: process.env.CI ? 1 : 0,
  use: {
    baseURL: 'http://127.0.0.1:4179',
    viewport: { width: 390, height: 844 },
  },
  webServer: {
    command: 'npx vite --port 4179 --strictPort --host 127.0.0.1',
    cwd: frontend,
    url: 'http://127.0.0.1:4179',
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
})
