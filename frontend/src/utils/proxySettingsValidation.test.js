import { describe, expect, it } from 'vitest'
import { validateProxyDraftRows } from './proxySettingsValidation'

describe('validateProxyDraftRows', () => {
  it('accepts complete alias and estimate rows', () => {
    expect(
      validateProxyDraftRows([{ alias: 'fast', targets: 'a, b' }], [{ model: 'a', mib: 8192 }]),
    ).toBe('')
  })

  it('rejects a half-filled alias row instead of dropping it', () => {
    expect(validateProxyDraftRows([{ alias: 'fast', targets: ' ' }], [])).toContain(
      'needs at least one target',
    )
    expect(validateProxyDraftRows([{ alias: '', targets: 'a' }], [])).toBe(
      'Every alias needs a name.',
    )
  })

  it('rejects missing, duplicate, and out-of-range VRAM estimates', () => {
    expect(validateProxyDraftRows([], [{ model: 'a', mib: '' }])).toContain('Enter a MiB estimate')
    expect(validateProxyDraftRows([], [{ model: '', mib: 1024 }])).toContain('Choose a model')
    expect(
      validateProxyDraftRows(
        [],
        [
          { model: 'a', mib: 1024 },
          { model: 'a', mib: 2048 },
        ],
      ),
    ).toContain('Only one VRAM estimate')
    expect(validateProxyDraftRows([], [{ model: 'a', mib: 0 }])).toContain('Enter a MiB estimate')
  })
})
