<template>
  <PageToolbar
    label="Library filters"
    :class="['library-toolbar compact-toolbar', { 'library-toolbar--filters-open': filtersOpen }]"
  >
    <template #search>
      <label class="sr-only" for="library-search">Search library</label>
      <InputText
        id="library-search"
        :model-value="query"
        type="search"
        class="w-full"
        placeholder="Search name or repository"
        @update:model-value="$emit('update:query', $event)"
      />
    </template>

    <Select
      :model-value="statusFilter"
      :options="statusOptions"
      option-label="label"
      option-value="value"
      input-id="library-status"
      aria-label="Status"
      class="library-toolbar__select"
      @update:model-value="$emit('update:statusFilter', $event)"
    />

    <Button
      :label="secondaryFilterCount ? `Filters (${secondaryFilterCount})` : 'Filters'"
      icon="pi pi-filter"
      size="small"
      severity="secondary"
      outlined
      :aria-expanded="filtersOpen ? 'true' : 'false'"
      aria-controls="library-secondary-filters"
      @click="$emit('update:filtersOpen', !filtersOpen)"
    />

    <div
      v-show="filtersOpen"
      id="library-secondary-filters"
      class="library-toolbar__secondary"
      role="group"
      aria-label="Library filters"
    >
      <Select
        :model-value="engineFilter"
        :options="engineOptions"
        option-label="label"
        option-value="value"
        input-id="library-engine"
        aria-label="Engine"
        @update:model-value="$emit('update:engineFilter', $event)"
      />
      <Select
        :model-value="taskFilter"
        :options="taskOptions"
        option-label="label"
        option-value="value"
        input-id="library-task"
        aria-label="Task"
        @update:model-value="$emit('update:taskFilter', $event)"
      />
      <Select
        :model-value="sortBy"
        :options="sortOptions"
        option-label="label"
        option-value="value"
        input-id="library-sort"
        aria-label="Sort"
        @update:model-value="$emit('update:sortBy', $event)"
      />
    </div>

    <LibrarySavedFilters :filters="presetFilters" @apply="$emit('apply-preset', $event)" />

    <template #actions>
      <div class="library-view" role="group" aria-label="Library layout">
        <Button
          label="Cards"
          size="small"
          text
          severity="secondary"
          class="library-view__button"
          :aria-pressed="viewMode === 'cards'"
          @click="$emit('change-view', 'cards')"
        />
        <Button
          label="List"
          size="small"
          text
          severity="secondary"
          class="library-view__button"
          :aria-pressed="viewMode === 'list'"
          @click="$emit('change-view', 'list')"
        />
      </div>
    </template>
  </PageToolbar>
</template>

<script setup>
import Button from 'primevue/button'
import InputText from 'primevue/inputtext'
import Select from 'primevue/select'
import PageToolbar from '@/components/common/PageToolbar.vue'
import LibrarySavedFilters from '@/components/models/LibrarySavedFilters.vue'

defineProps({
  query: { type: String, default: '' },
  statusFilter: { type: String, default: 'all' },
  engineFilter: { type: String, default: 'all' },
  taskFilter: { type: String, default: 'all' },
  sortBy: { type: String, default: 'name' },
  filtersOpen: { type: Boolean, default: false },
  viewMode: { type: String, default: 'cards' },
  secondaryFilterCount: { type: Number, default: 0 },
  engineOptions: { type: Array, default: () => [] },
  taskOptions: { type: Array, default: () => [] },
  presetFilters: { type: Object, default: () => ({}) },
})

defineEmits([
  'update:query',
  'update:statusFilter',
  'update:engineFilter',
  'update:taskFilter',
  'update:sortBy',
  'update:filtersOpen',
  'apply-preset',
  'change-view',
])

const statusOptions = [
  { label: 'All statuses', value: 'all' },
  { label: 'Running', value: 'running' },
  { label: 'Stopped', value: 'stopped' },
  { label: 'Needs attention', value: 'attention' },
]

const sortOptions = [
  { label: 'Name', value: 'name' },
  { label: 'Size', value: 'size' },
  { label: 'Recent use', value: 'recent' },
]
</script>

<style scoped>
.library-toolbar__select {
  flex: 0 0 11rem;
  min-width: 0;
}

.library-toolbar__secondary {
  flex-basis: 100%;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 10rem), 1fr));
  gap: var(--toolbar-gap);
}

.library-view {
  display: inline-flex;
  gap: 0.25rem;
}

.library-view__button[aria-pressed='true'] {
  color: var(--accent-primary);
  background: var(--accent-cyan-soft);
}

@media (max-width: 640px) {
  .library-toolbar__select {
    flex: 1 1 8rem;
    width: auto;
    min-width: 0;
  }

  .library-toolbar__secondary {
    grid-template-columns: minmax(0, 1fr);
  }
}

/* On desktop the filter bar is a compact control cluster, not a page-wide
   empty slab: cap the search field and let the controls sit together. */
@media (min-width: 641px) {
  .library-toolbar.compact-toolbar {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    width: auto;
    max-width: 52rem;
    gap: 0.4rem;
    padding: 0.45rem 0.5rem;
  }

  .library-toolbar :deep(.page-toolbar__search) {
    flex: 1 1 8rem;
    width: auto;
    min-width: 8rem;
    max-width: 24rem;
  }

  .library-toolbar :deep(.page-toolbar__actions) {
    margin-left: 0;
  }
}

/* On phones the closed filter bar is one line: search, Filters, view switch.
   Status, presets, engine/task/sort expand only when Filters is opened. */
@media (max-width: 640px) {
  .library-toolbar.compact-toolbar {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    width: 100%;
    gap: 0.4rem;
    padding: 0.45rem;
  }

  .library-toolbar :deep(.page-toolbar__search) {
    flex: 1 1 4rem;
    width: auto;
    min-width: 0;
  }

  .library-toolbar :deep(.page-toolbar__actions) {
    flex: 0 0 auto;
    width: auto;
    margin-left: 0;
    justify-content: flex-end;
  }

  .library-toolbar:not(.library-toolbar--filters-open) :deep(.page-toolbar__group) {
    display: contents;
  }

  .library-toolbar:not(.library-toolbar--filters-open) .library-toolbar__select,
  .library-toolbar:not(.library-toolbar--filters-open) :deep(.library-presets),
  .library-toolbar:not(.library-toolbar--filters-open) .library-toolbar__secondary {
    display: none;
  }

  .library-toolbar--filters-open :deep(.page-toolbar__group) {
    display: flex;
    flex: 1 1 100%;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    order: 2;
    width: 100%;
  }

  .library-toolbar--filters-open .library-toolbar__select {
    width: auto;
  }

  .library-toolbar :deep(.library-toolbar__secondary) {
    flex-basis: 100%;
  }
}

/* Linux Chromium font fallback renders the compact labels wider than Segoe UI.
   Preserve the single 320px row instead of allowing the view switch to wrap by
   a few pixels. */
@media (max-width: 360px) {
  .library-toolbar.compact-toolbar {
    gap: 0.3rem;
    padding: 0.45rem 0.35rem;
  }

  .library-toolbar.compact-toolbar :deep(.p-button) {
    padding-inline: 0.45rem;
  }

  .library-toolbar :deep(.page-toolbar__search) {
    flex-basis: 3rem;
  }
}
</style>
