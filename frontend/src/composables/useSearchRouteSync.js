import { nextTick, ref } from 'vue'

/** Coordinates catalog searches with browser route changes without stale writes. */
export function useSearchRouteSync({ route, router, buildQuery, queryEqual }) {
  const syncingToRoute = ref(false)
  const pendingRouteQuery = ref(null)
  let generation = 0

  function beginSearch() {
    return ++generation
  }

  function currentGeneration() {
    return generation
  }

  function invalidateSearch() {
    generation += 1
    syncingToRoute.value = false
    pendingRouteQuery.value = null
  }

  function shouldSkipRouteWatch() {
    return syncingToRoute.value && queryEqual(route.query, pendingRouteQuery.value)
  }

  async function syncToRoute() {
    const next = buildQuery()
    if (queryEqual(next, route.query)) return true
    const ticket = generation
    pendingRouteQuery.value = next
    syncingToRoute.value = true
    try {
      await router.replace({ name: 'search', query: next })
      if (ticket !== generation || !queryEqual(route.query, next)) return false
      return true
    } catch {
      return false
    } finally {
      await nextTick()
      if (ticket === generation) {
        syncingToRoute.value = false
        pendingRouteQuery.value = null
      }
    }
  }

  return {
    syncingToRoute,
    pendingRouteQuery,
    beginSearch,
    currentGeneration,
    invalidateSearch,
    shouldSkipRouteWatch,
    syncToRoute,
  }
}
