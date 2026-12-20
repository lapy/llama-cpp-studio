import { computed, ref } from 'vue'

/**
 * Editable voice-preset names: keep typed drafts, validate on blur, and expose
 * pending drafts so the parent form's unsaved-change guard includes them.
 */
export function useVoicePresetNameDrafts(config, rename) {
  const drafts = ref({})
  const errors = ref({})

  function clearVoicePresetNameDraft(name) {
    if (Object.prototype.hasOwnProperty.call(drafts.value, name)) {
      const next = { ...drafts.value }
      delete next[name]
      drafts.value = next
    }
    if (Object.prototype.hasOwnProperty.call(errors.value, name)) {
      const nextErrors = { ...errors.value }
      delete nextErrors[name]
      errors.value = nextErrors
    }
  }

  function voicePresetNameDraft(name) {
    return Object.prototype.hasOwnProperty.call(drafts.value, name) ? drafts.value[name] : name
  }

  function setVoicePresetNameDraft(name, value) {
    const nextErrors = { ...errors.value }
    delete nextErrors[name]
    errors.value = nextErrors
    drafts.value = { ...drafts.value, [name]: value == null ? '' : String(value) }
  }

  function commitVoicePresetRename(name) {
    if (!Object.prototype.hasOwnProperty.call(drafts.value, name)) return
    const draft = drafts.value[name]
    const trimmed = String(draft || '').trim()
    let error = ''
    if (!trimmed) error = 'Preset name is required.'
    else if (trimmed !== name && config.value?.voice_presets?.[trimmed]) {
      error = 'A preset with this name already exists.'
    }
    if (error) {
      errors.value = { ...errors.value, [name]: error }
      return
    }
    clearVoicePresetNameDraft(name)
    if (trimmed !== name) rename(name, draft)
  }

  function voicePresetRenameError(name) {
    return errors.value[name] || ''
  }

  const hasPendingVoicePresetRename = computed(() =>
    Object.entries(drafts.value).some(([name, value]) => String(value ?? '').trim() !== name),
  )

  return {
    clearVoicePresetNameDraft,
    voicePresetNameDraft,
    setVoicePresetNameDraft,
    commitVoicePresetRename,
    voicePresetRenameError,
    hasPendingVoicePresetRename,
  }
}
