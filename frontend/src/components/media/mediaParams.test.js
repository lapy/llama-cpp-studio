import { describe, expect, it } from 'vitest'
import {
  buildMediaJobParams,
  collectParamErrors,
  humanizeMediaKey,
  normalizeMediaParamSpecs,
  normalizeParamValueForSubmit,
  referenceAssetIds,
  resolvePresetParamValues,
  resolvePromptSpec,
  resolveReferenceLimit,
  resolveReusedParamValues,
  validateMediaParam,
} from './mediaParams'

describe('mediaParams', () => {
  it('normalizes array and keyed-map param specs from a manifest payload', () => {
    const fromArray = normalizeMediaParamSpecs([
      { key: 'frame_shape', type: 'enum', choices: ['a', 'b'], default: 'a' },
      { key: 'amount', label: 'Amount', type: 'number', min: 0.5, max: 2.5, step: 0.25 },
      { key: 'enabled', type: 'boolean', default: true },
    ])
    expect(fromArray).toHaveLength(3)
    expect(fromArray[0].label).toBe('Frame shape')
    expect(fromArray[0].choices).toEqual([
      { value: 'a', label: 'a' },
      { value: 'b', label: 'b' },
    ])
    expect(fromArray[1].min).toBe(0.5)
    expect(fromArray[1].max).toBe(2.5)
    expect(fromArray[1].step).toBe(0.25)

    const fromMap = normalizeMediaParamSpecs({
      choice: {
        type: 'enum',
        choices: [
          { value: 1, label: 'One' },
          { value: 2, label: 'Two' },
        ],
        default: 2,
      },
      inferred: { default: 3 },
      flag: { default: false },
    })
    expect(fromMap.map((spec) => spec.key)).toEqual(['choice', 'inferred', 'flag'])
    expect(fromMap[0].choices).toEqual([
      { value: 1, label: 'One' },
      { value: 2, label: 'Two' },
    ])
    expect(fromMap[1].type).toBe('integer')
    expect(fromMap[2].type).toBe('boolean')
  })

  it('resolves preset defaults over kind defaults and hydrates reused job params', () => {
    const preset = {
      params: [
        { key: 'steps', type: 'integer', min: 1, max: 30, default: 6 },
        { key: 'variant', type: 'enum', choices: ['a', 'b'], default: 'a' },
        { key: 'seed', type: 'integer', min: 0, max: 100, default: 1 },
      ],
      defaults: { steps: 12, variant: 'b' },
    }
    expect(resolvePresetParamValues(preset)).toEqual({ steps: 12, variant: 'b', seed: 1 })

    const reused = resolveReusedParamValues(preset, {
      prompt: 'Do not treat me as a param',
      ref_asset_ids: ['asset-a'],
      steps: 17,
      variant: 'a',
      retired: 'ignored',
    })
    expect(reused).toEqual({ steps: 17, variant: 'a', seed: 1 })
  })

  it('validates enum choices, integer/number bounds, booleans, and string lengths', () => {
    const intSpec = { key: 'count', type: 'integer', min: 2, max: 6 }
    expect(validateMediaParam(intSpec, 4)).toBe('')
    expect(validateMediaParam(intSpec, 1)).toBe('Enter a value between 2 and 6.')
    expect(validateMediaParam(intSpec, 7)).toBe('Enter a value between 2 and 6.')
    expect(validateMediaParam(intSpec, 4.5)).toBe('Enter a whole number.')
    expect(validateMediaParam(intSpec, null)).toBe('Enter a whole number.')

    const floatSpec = { key: 'scale', type: 'number', min: 0.5, max: null }
    expect(validateMediaParam(floatSpec, 0.5)).toBe('')
    expect(validateMediaParam(floatSpec, 0.4)).toBe('Enter a value of at least 0.5.')
    expect(validateMediaParam(floatSpec, '0.75')).toBe('')
    expect(validateMediaParam(floatSpec, 'nope')).toBe('Enter a number.')

    const enumSpec = {
      key: 'shape',
      type: 'enum',
      choices: [
        { value: 'a', label: 'A' },
        { value: 'b', label: 'B' },
      ],
    }
    expect(validateMediaParam(enumSpec, 'a')).toBe('')
    expect(validateMediaParam(enumSpec, 'c')).toBe('Choose one of the available options.')
    expect(validateMediaParam(enumSpec, '')).toBe('Choose an option.')

    expect(validateMediaParam({ key: 'on', type: 'boolean' }, false)).toBe('')
    expect(validateMediaParam({ key: 'on', type: 'boolean' }, null)).toBe('Choose on or off.')

    const textSpec = { key: 'name', type: 'string', max_length: 5, required: true }
    expect(validateMediaParam(textSpec, '')).toBe('Enter a value.')
    expect(validateMediaParam(textSpec, 'abcdef')).toBe('Use at most 5 characters.')
    expect(validateMediaParam({ ...textSpec, required: false }, '')).toBe('')
  })

  it('collects errors and builds typed submit params', () => {
    const specs = normalizeMediaParamSpecs([
      { key: 'count', type: 'integer', min: 1, max: 5, default: 2 },
      { key: 'scale', type: 'number', min: 0, max: 1, default: 0.5 },
      { key: 'variant', type: 'enum', choices: [{ value: 1, label: 'One' }], default: 1 },
      { key: 'enabled', type: 'boolean', default: true },
    ])
    expect(collectParamErrors(specs, { count: 9, scale: 0.5, variant: 1, enabled: true })).toEqual({
      count: 'Enter a value between 1 and 5.',
    })
    expect(
      buildMediaJobParams(specs, {
        count: '4',
        scale: '0.25',
        variant: '1',
        enabled: false,
      }),
    ).toEqual({ count: 4, scale: 0.25, variant: 1, enabled: false })
    expect(normalizeParamValueForSubmit(specs[3], '')).toBe(false)
  })

  it('resolves prompt and reference limits from the payload and collects asset ids', () => {
    expect(
      resolvePromptSpec({
        prompt: { label: 'Instruction', required: false, max_length: 120, placeholder: 'Say' },
      }),
    ).toEqual({ label: 'Instruction', required: false, maxLength: 120, placeholder: 'Say' })
    expect(resolvePromptSpec({})).toEqual({
      label: 'Prompt',
      required: true,
      maxLength: null,
      placeholder: 'Describe what you want to generate…',
    })
    expect(resolveReferenceLimit({ max_reference_images: 3 })).toBe(3)
    expect(resolveReferenceLimit({ max_reference_images: 0 })).toBe(0)
    expect(resolveReferenceLimit({})).toBe(0)
    expect(
      referenceAssetIds([
        { asset_id: 'asset-a' },
        'asset-b',
        { asset_id: '' },
        { asset_id: 'asset-c' },
      ]),
    ).toEqual(['asset-a', 'asset-b', 'asset-c'])
    expect(humanizeMediaKey('sol_vae_decode')).toBe('Sol vae decode')
  })
})
