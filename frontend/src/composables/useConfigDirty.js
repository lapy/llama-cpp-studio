import { computed } from 'vue'

/** Form-level pending checks include invalid aliases and typed voice-preset names. */
export function useConfigDirty({ requestAliasesValid, audioModelConfig, config, savedConfig }) {
  return computed(() => {
    try {
      return (
        !requestAliasesValid.value ||
        Boolean(audioModelConfig?.hasPendingVoicePresetRename?.value) ||
        JSON.stringify(config.value) !== JSON.stringify(savedConfig.value)
      )
    } catch {
      return false
    }
  })
}
