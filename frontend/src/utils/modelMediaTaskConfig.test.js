import { describe, expect, it } from 'vitest'

import {
  MEDIA_TASK_CONFIG_KEYS,
  applyMediaTaskConfig,
  buildMediaTaskPayload,
  mediaTaskConfigFromApi,
  normalizeMediaTaskHandler,
  normalizeMediaTaskOverrides,
} from './modelMediaTaskConfig'

describe('modelMediaTaskConfig', () => {
  it('leaves keys absent when the API did not send them', () => {
    expect(mediaTaskConfigFromApi({ engine: 'fixture_engine', engines: {} })).toEqual({})
    expect(mediaTaskConfigFromApi(null)).toEqual({})
  })

  it('copies and normalizes handler and override maps from API configs', () => {
    expect(
      mediaTaskConfigFromApi({
        media_task_handler: '  fixture_handler  ',
        media_task_presets: { kind_a: ' preset_a ', kind_b: '', invalid: 42 },
        media_task_gpu_profiles: ['not-a-map'],
      }),
    ).toEqual({
      media_task_handler: 'fixture_handler',
      media_task_presets: { kind_a: 'preset_a' },
      media_task_gpu_profiles: {},
    })
    expect(normalizeMediaTaskHandler(42)).toBe('')
    expect(normalizeMediaTaskOverrides(null)).toEqual({})
  })

  it('omits media keys from legacy payloads and writes explicit clears', () => {
    expect(buildMediaTaskPayload({ engine: 'fixture_engine', engines: {} })).toEqual({})
    expect(
      buildMediaTaskPayload({
        media_task_handler: '',
        media_task_presets: {},
        media_task_gpu_profiles: {},
      }),
    ).toEqual({ media_task_handler: '', media_task_presets: {}, media_task_gpu_profiles: {} })
    expect(
      buildMediaTaskPayload({
        media_task_handler: ' fixture_handler ',
        media_task_presets: { kind_a: ' preset_a ' },
        media_task_gpu_profiles: { kind_b: 'profile_b' },
      }),
    ).toEqual({
      media_task_handler: 'fixture_handler',
      media_task_presets: { kind_a: 'preset_a' },
      media_task_gpu_profiles: { kind_b: 'profile_b' },
    })
  })

  it('applies the emitted selection and clears previous overrides on a handler change', () => {
    const config = {
      engine: 'fixture_engine',
      media_task_handler: 'old_handler',
      media_task_presets: { kind_a: 'preset_a' },
      media_task_gpu_profiles: { kind_a: 'profile_a' },
    }
    applyMediaTaskConfig(config, { handler: ' new_handler ', presets: {}, gpuProfiles: {} })
    expect(config.media_task_handler).toBe('new_handler')
    expect(config.media_task_presets).toEqual({})
    expect(config.media_task_gpu_profiles).toEqual({})

    applyMediaTaskConfig(config, {
      handler: 'new_handler',
      presets: { kind_a: 'preset_b' },
      gpuProfiles: { kind_a: 'profile_b' },
    })
    expect(config.media_task_handler).toBe('new_handler')
    expect(config.media_task_presets).toEqual({ kind_a: 'preset_b' })
    expect(config.media_task_gpu_profiles).toEqual({ kind_a: 'profile_b' })
  })

  it('pins the top-level keys the view preserves', () => {
    expect(MEDIA_TASK_CONFIG_KEYS).toEqual([
      'media_task_handler',
      'media_task_presets',
      'media_task_gpu_profiles',
      'media_task_defaults',
      'media_task_reference_limit',
    ])
    expect(Object.isFrozen(MEDIA_TASK_CONFIG_KEYS)).toBe(true)
  })

  it('preserves task defaults and the reference limit through load and save', () => {
    const api = mediaTaskConfigFromApi({
      media_task_handler: 'fixture_handler',
      media_task_defaults: { duration: 7, steps: 4, aspect_ratio: '9:16', sol_vae: false },
      media_task_reference_limit: 2,
    })
    expect(api).toEqual({
      media_task_handler: 'fixture_handler',
      media_task_defaults: { duration: 7, steps: 4, aspect_ratio: '9:16', sol_vae: false },
      media_task_reference_limit: 2,
    })
    expect(buildMediaTaskPayload(api)).toEqual(api)
    expect(
      buildMediaTaskPayload({ media_task_defaults: null, media_task_reference_limit: -1 }),
    ).toEqual({ media_task_defaults: {}, media_task_reference_limit: null })
  })
})
