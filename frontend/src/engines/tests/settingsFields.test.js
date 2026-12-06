import { describe, expect, it } from 'vitest'

import { humanizeSettingKey, settingsFieldForKey } from '../settingsFields'

const REQUIRED_KEYS = [
  'source_repo',
  'source_branch',
  'pip_version',
  'release_version',
  'compat_sm70',
  'compat_torch_index_url',
  'compat_torch_spec',
]

describe('settingsFieldForKey', () => {
  it('provides metadata for every curated install-settings key', () => {
    for (const key of REQUIRED_KEYS) {
      const field = settingsFieldForKey(key)
      expect(field.key, key).toBe(key)
      expect(field.label, key).toBeTruthy()
      expect(field.label, key).not.toBe(key)
      expect(field.hint, key).toBeTruthy()
      expect(['text', 'boolean'], key).toContain(field.type)
      expect(typeof field.order, key).toBe('number')
      expect(field.group, key).toBeTruthy()
    }
  })

  it('types the SM70 compatibility switch as a boolean', () => {
    expect(settingsFieldForKey('compat_sm70').type).toBe('boolean')
    expect(settingsFieldForKey('compat_sm70').group).toBe('Compatibility')
  })

  it('orders curated fields so related settings stay together', () => {
    const sourceRepo = settingsFieldForKey('source_repo')
    const sourceBranch = settingsFieldForKey('source_branch')
    const pipVersion = settingsFieldForKey('pip_version')
    const compatSm70 = settingsFieldForKey('compat_sm70')

    expect(sourceRepo.order).toBeLessThan(sourceBranch.order)
    expect(sourceBranch.order).toBeLessThan(pipVersion.order)
    expect(pipVersion.order).toBeLessThan(compatSm70.order)
    expect(sourceRepo.group).toBe(sourceBranch.group)
    expect(settingsFieldForKey('compat_torch_index_url').group).toBe(compatSm70.group)
    expect(settingsFieldForKey('compat_torch_spec').group).toBe(compatSm70.group)
  })

  it('humanizes an unknown key instead of exposing the raw identifier', () => {
    const field = settingsFieldForKey('custom_new_key')

    expect(field.key).toBe('custom_new_key')
    expect(field.label).toBe('Custom new key')
    expect(field.type).toBe('text')
    expect(field.group).toBe('Other')
    expect(field.placeholder).toBe('')
    expect(field.hint).toBe('')
  })

  it('returns a fresh object so callers cannot mutate the shared metadata', () => {
    const first = settingsFieldForKey('source_repo')
    expect(first).not.toBe(settingsFieldForKey('source_repo'))
    first.label = 'mutated'
    expect(settingsFieldForKey('source_repo').label).toBe('Source repo URL')
  })

  it('keeps the fallback label usable for empty and camelCase keys', () => {
    expect(humanizeSettingKey('')).toBe('Setting')
    expect(humanizeSettingKey('releaseVersion')).toBe('Release version')
    expect(settingsFieldForKey('').label).toBe('Setting')
  })
})
