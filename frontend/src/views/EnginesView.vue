<template>
  <div class="engines-view page-shell page-shell--relaxed page-shell--wide">
    <PageHeader
      title="Engines"
      description="Studio installs and versions each runtime separately. Open an engine card to install a build, activate a version, check upstream for updates, or change its build settings."
    >
      <template #meta>
        <Tag :value="engineCountLabel" severity="secondary" />
      </template>
      <template #actions>
        <Button
          label="Refresh"
          icon="pi pi-refresh"
          severity="secondary"
          outlined
          size="small"
          :loading="overviewRefreshing"
          @click="refreshEnginesOverview"
        />
      </template>
    </PageHeader>

    <!-- ── Engines overview ───────────────────────────────── -->
    <PageSection
      id="runtime-engines"
      title="Runtime engines"
      description="Filter by task or hardware, then choose an engine to manage its installed versions."
      variant="plain"
    >
      <template #actions>
        <Button
          :icon="enginesExpanded ? 'pi pi-chevron-up' : 'pi pi-chevron-down'"
          text
          severity="secondary"
          size="small"
          :aria-label="enginesExpanded ? 'Collapse runtime engines' : 'Expand runtime engines'"
          :aria-expanded="enginesExpanded"
          aria-controls="engine-catalog-body"
          @click="enginesExpanded = !enginesExpanded"
        />
      </template>
      <Transition name="ev-collapse">
        <div v-show="enginesExpanded" id="engine-catalog-body" class="engine-catalog__body">
          <EngineFiltersBar
            v-model:task="engineTaskFilter"
            v-model:hardware="engineHardwareFilter"
            :summary="engineFilterSummary"
            @reset="resetEngineFilters"
          />
          <LoadingState v-if="overviewLoading" message="Loading runtime engines…" />
          <EngineCatalogUnavailable
            v-else-if="catalogUnavailable"
            :retrying="overviewRefreshing"
            @retry="refreshEnginesOverview"
          />
          <EmptyState
            v-else-if="!visibleEngineCount"
            icon="pi pi-filter-slash"
            title="No engines match these filters"
            description="The task and hardware filters hide every runtime Studio can install right now."
          >
            <Button
              label="Reset filters"
              icon="pi pi-filter-slash"
              severity="secondary"
              outlined
              @click="resetEngineFilters"
            />
          </EmptyState>
          <div v-else class="engine-grid">
            <!-- Generic, descriptor-driven cards: every engine is rendered from
                 its server descriptor (`genericPanel` / YAML-onboarded), so
                 onboarding one needs no view edits and no client registry
                 entry. The server advertises an engine's lifecycle only when it
                 is enabled, which is where the audio feature flag applies. -->
            <GenericEnginePanel
              v-for="descriptor in visibleGenericEngineDescriptors"
              :key="descriptor.id"
              :style="{ order: genericEngineOrder(descriptor) }"
              :descriptor="descriptor"
            />
          </div>
        </div>
      </Transition>
    </PageSection>
  </div>
</template>

<script setup>
import EngineFiltersBar from '@/components/engines/EngineFiltersBar.vue'
import GenericEnginePanel from '@/components/engines/GenericEnginePanel.vue'
import { useEngineOverviewFilters } from '@/composables/useEngineOverviewFilters'
import { ref, computed, onMounted, onUnmounted } from 'vue'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import PageHeader from '@/components/common/PageHeader.vue'
import PageSection from '@/components/common/PageSection.vue'
import EmptyState from '@/components/common/EmptyState.vue'
import LoadingState from '@/components/common/LoadingState.vue'
import EngineCatalogUnavailable from '@/components/engines/EngineCatalogUnavailable.vue'
import { ENGINE_DESCRIPTORS, engineIdForManager, engineLabel } from '@/engines/registry'
import * as engineCatalog from '@/composables/engineCatalog'
import { useEnginesStore } from '@/stores/engines'
import { useProgressStore } from '@/stores/progress'
import { useEnginesOverviewRefresh } from '@/composables/useEnginesOverviewRefresh'

const enginesStore = useEnginesStore()
const progressStore = useProgressStore()
const toast = useToast()

const enginesExpanded = ref(true)
// First catalog load only: the page shows LoadingState until the descriptor,
// version and status fetches settle, then never blocks the section again.
const overviewLoading = ref(true)
const catalogUnavailable = computed(
  () => !overviewLoading.value && !enginesStore.engineDescriptors.length,
)
const { refreshing: overviewRefreshing, refresh: refreshEnginesOverview } =
  useEnginesOverviewRefresh(enginesStore, () =>
    toast.add({
      severity: 'error',
      summary: 'Some engine information could not be refreshed',
      detail: 'Showing the last available engines, versions, and statuses. Try again.',
      life: 5000,
    }),
  )

const {
  task: engineTaskFilter,
  hardware: engineHardwareFilter,
  reset: resetEngineFilters,
} = useEngineOverviewFilters()

// Every engine renders from its server descriptor through the generic panel, so
// there are no pinned cards left to count. The catalog composable still takes
// the pinned-card collections for its installed/total summary.
const noPinnedCards = computed(() => [])

const {
  visible: visibleGenericEngineDescriptors,
  order: genericEngineOrder,
  label: engineCountLabel,
  summary: engineFilterSummary,
} = engineCatalog.useEngineCatalog({
  engineDescriptors: computed(() => enginesStore.engineDescriptors),
  taskFilter: engineTaskFilter,
  hardwareFilter: engineHardwareFilter,
  cards: noPinnedCards,
  visibleCards: noPinnedCards,
  versionsByEngine: enginesStore.serverVersions,
})

// Cards the current filters keep on the page; the empty state only appears
// when nothing at all is left to open.
const visibleEngineCount = computed(() => visibleGenericEngineDescriptors.value.length)

async function loadEnginesOverview() {
  overviewLoading.value = true
  try {
    await enginesStore.fetchAll()
  } finally {
    overviewLoading.value = false
  }
}

// ── Lifecycle ──────────────────────────────────────────────
let unsubscribeTaskUpdated = null

onMounted(() => {
  void loadEnginesOverview()
  unsubscribeTaskUpdated = progressStore.subscribe('task_updated', async (task) => {
    if (task?.status !== 'completed' && task?.status !== 'failed') return

    const manager = task?.metadata?.manager

    if (manager === 'cuda') {
      await enginesStore.fetchCudaStatus()
      return
    }

    const managerEngineId = engineIdForManager(manager)
    const managerDescriptor = enginesStore.engineDescriptors.find(
      (descriptor) => descriptor.id === manager,
    )
    const managerUsesGenericPanel =
      Boolean(manager) &&
      managerDescriptor?.generic_lifecycle === true &&
      (!ENGINE_DESCRIPTORS[manager] || ENGINE_DESCRIPTORS[manager].genericPanel === true)
    if (managerUsesGenericPanel) {
      // Task completion for an engine rendered by the generic panel: version
      // rows always, per-engine status only when the lifecycle serves it.
      await engineCatalog.refreshGenericEngineTask(enginesStore, managerDescriptor, manager)
      return
    }
    if (managerEngineId) {
      // Offline / old-server fallback for engines the server does not describe
      // yet: their status + version rows still refresh through the generic
      // venv helpers (no per-engine status API).
      if (task.status === 'failed') {
        toast.add({
          severity: 'error',
          summary: `${engineLabel(manager)} install failed`,
          detail: task.message || `${engineLabel(manager)} operation failed`,
          life: 5000,
        })
      }
      await Promise.allSettled([
        enginesStore.venvFetchStatus(managerEngineId),
        enginesStore.fetchLlamaVersions(),
      ])
      return
    }

    // Native CMake builds report `metadata.engine` (no manager). Resolve the
    // SAME generic-panel refresh through that key: version rows always, status
    // only when the lifecycle serves it — never a bespoke native branch.
    const taskEngine = String(task?.metadata?.engine || '')
    const taskDescriptor = enginesStore.engineDescriptors.find(
      (descriptor) => descriptor.id === taskEngine,
    )
    const taskUsesGenericPanel =
      Boolean(taskEngine) &&
      taskDescriptor?.generic_lifecycle === true &&
      (!ENGINE_DESCRIPTORS[taskEngine] || ENGINE_DESCRIPTORS[taskEngine].genericPanel === true)
    if (taskUsesGenericPanel) {
      await engineCatalog.refreshGenericEngineTask(enginesStore, taskDescriptor, taskEngine)
      // The page's system summary still tracks build completions.
      if (task?.type === 'build') await enginesStore.fetchSystemStatus()
      return
    }

    if (task?.type === 'build') {
      await Promise.allSettled([
        enginesStore.fetchLlamaVersions(),
        enginesStore.fetchSystemStatus(),
      ])
    }
  })
})

onUnmounted(() => {
  if (unsubscribeTaskUpdated) unsubscribeTaskUpdated()
})
</script>

<style scoped>
/* The catalog is the page's primary content: the shared PageSection is plain,
   and the card/toolbar/state chrome comes from the shared primitives. */
.engines-view {
  min-width: 0;
}

.engine-catalog__body {
  display: flex;
  flex-direction: column;
  gap: var(--section-gap);
  min-width: 0;
}

.engine-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 19rem), 1fr));
  gap: 0.75rem;
  min-width: 0;
}

/* Collapse transition; the global reduced-motion rule disables it. */
.ev-collapse-enter-active,
.ev-collapse-leave-active {
  transition: opacity 0.15s ease;
}

.ev-collapse-enter-from,
.ev-collapse-leave-to {
  opacity: 0;
}

@media (max-width: 640px) {
  .engine-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
