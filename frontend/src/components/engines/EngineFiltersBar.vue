<template>
  <PageToolbar class="engine-filters compact-toolbar" label="Engine filters">
    <label class="compact-field">
      <span class="compact-label sr-only">Task</span>
      <select id="engine-task-filter" v-model="task">
        <option value="all">All tasks</option>
        <option value="text">Text</option>
        <option value="embeddings">Embeddings</option>
        <option value="audio">Audio</option>
      </select>
    </label>
    <label class="compact-field">
      <span class="compact-label sr-only">Hardware</span>
      <select id="engine-hardware-filter" v-model="hardware">
        <option value="all">Any hardware</option>
        <option value="cpu">CPU-capable</option>
        <option value="sm70">SM70 / V100</option>
      </select>
    </label>
    <template v-if="summary" #summary>
      <span class="engine-filters__summary">{{ summary }}</span>
    </template>
    <template #actions>
      <Button
        class="engine-filters__reset"
        :class="{ 'engine-filters__reset--inactive': task === 'all' && hardware === 'all' }"
        label="Reset filters"
        icon="pi pi-filter-slash"
        severity="secondary"
        text
        size="small"
        @click="emit('reset')"
      />
    </template>
  </PageToolbar>
</template>

<script setup>
import Button from 'primevue/button'
import PageToolbar from '@/components/common/PageToolbar.vue'

const task = defineModel('task', { type: String, default: 'all' })
const hardware = defineModel('hardware', { type: String, default: 'all' })

defineProps({
  /** Honest result count for the current filters, e.g. "Showing 3 of 11 engines". */
  summary: { type: String, default: '' },
})

const emit = defineEmits(['reset'])
</script>

<style scoped>
/* Layout only: control density and the touched state come from .compact-*. */
.engine-filters.compact-toolbar {
  width: fit-content;
  max-width: 100%;
  flex-direction: row;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
  padding: 0.45rem 0.5rem;
}

.engine-filters .compact-field {
  flex: 0 1 11rem;
  width: 11rem;
}

.engine-filters select {
  display: block;
  width: 100%;
  max-width: 100%;
}

.engine-filters__summary {
  font-size: var(--text-xs);
}

.engine-filters :deep(.page-toolbar__actions) {
  margin-left: 0;
}

@media (max-width: 640px) {
  .engine-filters.compact-toolbar {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    width: 100%;
    padding: 0.45rem;
  }

  .engine-filters :deep(.page-toolbar__group) {
    flex: 1 1 auto;
    flex-wrap: nowrap;
    gap: 0.4rem;
    width: auto;
  }

  .engine-filters :deep(.compact-label) {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    clip-path: inset(50%);
    white-space: nowrap;
    border: 0;
  }

  .engine-filters .compact-field {
    flex: 1 1 0;
    width: auto;
    min-width: 0;
  }

  .engine-filters .compact-field:first-child {
    flex-grow: 0.8;
  }

  .engine-filters .compact-field:nth-child(2) {
    flex-grow: 1.2;
  }

  .engine-filters :deep(.page-toolbar__summary) {
    display: none;
  }

  .engine-filters .engine-filters__reset--inactive {
    display: none;
  }

  .engine-filters :deep(.page-toolbar__actions) {
    flex: 0 0 auto;
    width: auto;
    flex-wrap: nowrap;
    justify-content: flex-end;
  }
}
</style>
