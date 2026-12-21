import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { defineConfig } from '@playwright/test'

const e2e = path.dirname(fileURLToPath(import.meta.url))
const frontend = path.resolve(e2e, '..')
const repoRoot = path.resolve(frontend, '..')
const dataRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'studio-production-smoke-'))
const baseURL = 'http://127.0.0.1:8099'

export default defineConfig({
  testDir: e2e,
  testMatch: /production-smoke\.spec\.mjs/,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  projects: [{ name: 'chromium', use: { browserName: 'chromium' } }],
  workers: 1,
  retries: 0,
  reporter: 'line',
  use: { baseURL, viewport: { width: 1440, height: 900 } },
  webServer: {
    command: 'python -m uvicorn backend.main:app --host 127.0.0.1 --port 8099',
    cwd: repoRoot,
    env: { ...process.env, STUDIO_DATA_DIR: dataRoot },
    url: baseURL,
    reuseExistingServer: false,
    timeout: 120_000,
  },
})
