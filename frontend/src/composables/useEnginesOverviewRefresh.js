import { ref } from 'vue'

/**
 * Refresh the Engines overview in dependency order: descriptors first, then
 * version and server-backed status reads that are keyed by those descriptors.
 */
export function useEnginesOverviewRefresh(store, onProblem) {
  const refreshing = ref(false)

  async function refresh() {
    if (refreshing.value) return
    refreshing.value = true
    try {
      let descriptorFailed = false
      try {
        await store.fetchEngineDescriptors()
      } catch {
        descriptorFailed = true
      }
      const results = await Promise.allSettled([
        store.fetchLlamaVersions(),
        store.fetchServerBackedStatuses(),
      ])
      if (descriptorFailed || results.some((result) => result.status === 'rejected')) {
        onProblem?.()
      }
    } finally {
      refreshing.value = false
    }
  }

  return { refreshing, refresh }
}
