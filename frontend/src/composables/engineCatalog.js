/**
 * Catalog helpers for the Engines page's generic (server-described) cards.
 *
 * An engine renders through the generic card/dialog when it has no local
 * presentation entry (YAML-only onboarding) OR when its registry descriptor is
 * explicitly migrated (`genericPanel: true`). Migrated engines keep their
 * presentation overlay (icon/card/copy) but share ONE behavior surface, so the
 * view never renders two cards for one engine.
 */

import { computed } from 'vue'
import { ENGINE_DESCRIPTORS, serverBackedEngines } from '@/engines/registry'
import { engineCardOrder, engineMatchesFilters } from './engineReadiness'

/** True when the server descriptor reports an installed/active engine. */
export function isGenericEngineInstalled(descriptor, versions = []) {
  return (
    versions.length > 0 ||
    Number(descriptor?.installed_versions) > 0 ||
    Boolean(descriptor?.active_version)
  )
}

/** Local presentation entries that still render through their pinned card. */
export function pinnedEngineIds() {
  return Object.keys(ENGINE_DESCRIPTORS).filter(
    (engineId) => ENGINE_DESCRIPTORS[engineId].genericPanel !== true,
  )
}

/** Refresh a generic-panel engine after its task completes. */
export async function refreshGenericEngineTask(store, descriptor, engineId) {
  const jobs = [store.fetchLlamaVersions()]
  if ((descriptor?.generic_verbs || []).includes('status')) {
    jobs.push(store.venvFetchStatus(engineId))
  }
  await Promise.allSettled(jobs)
}

/**
 * Everything the page needs for the generic card family: the descriptor list,
 * the filtered list, card order/installed helpers, and the header/filter
 * counts across BOTH families. Generic engines must count toward "installed"
 * and the filter summary, otherwise the page silently excludes them.
 */
export function useEngineCatalog({
  engineDescriptors,
  taskFilter,
  hardwareFilter,
  cards,
  visibleCards,
  versionsByEngine = {},
}) {
  const descriptors = computed(() =>
    serverBackedEngines(engineDescriptors.value).filter((descriptor) => {
      const local = ENGINE_DESCRIPTORS[descriptor.id]
      return !local || local.genericPanel === true
    }),
  )
  const visible = computed(() =>
    descriptors.value.filter((descriptor) =>
      engineMatchesFilters(descriptor, {
        task: taskFilter.value,
        hardware: hardwareFilter.value,
      }),
    ),
  )
  const total = computed(() => cards.value.length + descriptors.value.length)
  const installed = computed(
    () =>
      cards.value.filter((card) => card.count > 0).length +
      descriptors.value.filter((descriptor) =>
        isGenericEngineInstalled(descriptor, versionsByEngine?.[descriptor.id] || []),
      ).length,
  )
  const label = computed(() => `${installed.value} of ${total.value} engines installed`)
  const summary = computed(() => {
    const shown = visibleCards.value.length + visible.value.length
    if (taskFilter.value === 'all' && hardwareFilter.value === 'all') {
      return `${total.value} engines`
    }
    return `${shown} of ${total.value} engines match`
  })
  return {
    descriptors,
    visible,
    order: (descriptor) => engineCardOrder(descriptor),
    label,
    summary,
  }
}
