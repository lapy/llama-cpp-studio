/**
 * Refresh library lists after a download was accepted. These reads are
 * best-effort: a read failure must not turn the accepted download into a
 * reported mutation failure.
 */
export async function refreshDownloadedLibrary(modelStore, artifactFormat) {
  try {
    await modelStore.fetchModels()
    if (artifactFormat === 'safetensors') {
      await modelStore.fetchSafetensorsModels()
    }
  } catch {
    // The model store retains its own read-error state.
  }
}

/** Warm both library lists without letting either rejection abort search setup. */
export async function warmLibraries(modelStore) {
  await Promise.allSettled([
    !modelStore.models.length ? modelStore.fetchModels() : Promise.resolve(),
    !modelStore.safetensorsModels.length ? modelStore.fetchSafetensorsModels() : Promise.resolve(),
  ])
}
