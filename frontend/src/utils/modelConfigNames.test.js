import { describe, expect, it } from 'vitest'

import {
  modelNamesFromConfig,
  pickModelNames,
  stripEngineNames,
  withoutModelNames,
} from './modelConfigNames'

describe('modelConfigNames', () => {
  it('prefers model-level names and falls back to the active engine section', () => {
    const config = {
      engine: 'primary_engine',
      model_alias: 'model-name',
      swap_aliases: ['model-alias'],
      engines: {
        primary_engine: {
          model_alias: 'legacy-name',
          swap_aliases: ['legacy-alias'],
          set_params_by_id: [{ sub_id: 'fast', params: {} }],
          ctx_size: 4096,
        },
        secondary_engine: { model_alias: 'other-name', ctx_size: 2048 },
      },
    }
    expect(modelNamesFromConfig(config, 'primary_engine')).toEqual({
      model_alias: 'model-name',
      swap_aliases: ['model-alias'],
      set_params_by_id: [{ sub_id: 'fast', params: {} }],
    })
    expect(pickModelNames(config)).toEqual({
      model_alias: 'model-name',
      swap_aliases: ['model-alias'],
    })
  })

  it('removes name fields from engine snapshots without mutating the source', () => {
    const section = {
      temperature: 0.7,
      model_alias: 'old-name',
      swap_aliases: ['old-alias'],
      set_params_by_id: [{ sub_id: 'fast', params: {} }],
    }
    expect(withoutModelNames(section)).toEqual({ temperature: 0.7 })
    expect(section.model_alias).toBe('old-name')
    expect(
      stripEngineNames({ primary_engine: section, secondary_engine: { ctx_size: 2048 } }),
    ).toEqual({
      primary_engine: { temperature: 0.7 },
      secondary_engine: { ctx_size: 2048 },
    })
  })
})
