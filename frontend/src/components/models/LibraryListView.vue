<template>
  <div class="table-shell library-list">
    <div class="table-shell__scroll">
      <table class="library-list__table" aria-label="Model library">
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Runtime</th>
            <th scope="col">Status</th>
            <th scope="col" class="library-list__size-heading">Size</th>
            <th scope="col" class="library-list__actions-heading">Actions</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="line in lines"
            :key="line.key"
            class="library-list__row"
            :class="{
              'library-list__row--variant': line.kind === 'variant',
              'is-running': line.running,
            }"
          >
            <td class="library-list__model">
              <div class="library-list__identity">
                <input
                  v-if="line.quant"
                  type="checkbox"
                  class="library-list__select"
                  :checked="isSelected(line.quant.id)"
                  :aria-label="`Select ${line.title}`"
                  @change="$emit('toggle-selection', line.quant.id)"
                />
                <div class="library-list__identity-text">
                  <span class="library-list__name" :title="line.title">{{ line.title }}</span>
                  <span v-if="line.repo && line.kind !== 'variant'" class="library-list__repo">{{
                    line.repo
                  }}</span>
                  <div
                    v-if="line.taskLabels?.length"
                    class="library-list__tasks"
                    aria-label="Tasks"
                  >
                    <Tag
                      v-for="task in line.taskLabels"
                      :key="`task-${line.key}-${task}`"
                      :value="task"
                      severity="success"
                    />
                  </div>
                </div>
              </div>
            </td>
            <td class="library-list__runtime">
              <div class="library-list__runtime-cluster">
                <Tag v-if="line.engine" :value="line.engine" severity="secondary" />
                <Tag v-if="line.format" :value="line.format" severity="info" />
                <Tag v-if="line.variant" :value="line.variant" severity="secondary" />
                <span
                  v-if="line.kind === 'group' && line.variantCount"
                  class="library-list__variant-count"
                >
                  {{ line.variantCount }} {{ line.variantCount === 1 ? 'variant' : 'variants' }}
                </span>
              </div>
            </td>
            <td class="library-list__state">
              <Tag
                v-if="line.status"
                :value="line.status"
                :severity="line.statusSeverity || 'secondary'"
                :title="line.statusDetail"
                role="status"
              />
              <Tag
                v-else
                :value="line.kind === 'group' ? 'Variants' : 'Stopped'"
                severity="secondary"
                role="status"
              />
            </td>
            <td class="library-list__size">
              <strong>{{ line.size || '—' }}</strong>
              <small v-if="line.kind === 'group'">Total on disk</small>
            </td>
            <td class="library-list__actions">
              <ModelCardActions
                v-if="line.quant"
                :model="line.quant"
                :name="line.title"
                compact
                :is-starting="isStarting(line.quant)"
                :is-stopping="isStopping(line.quant)"
                @start="$emit('start', line.quant.id)"
                @stop="$emit('stop', line.quant.id)"
                @configure="$emit('configure', line.quant.id)"
                @audio="$emit('audio', line.quant.id)"
                @connect="$emit('connect', line.quant)"
                @refresh="$emit('refresh')"
                @delete="$emit('delete', line.quant.id)"
              />
              <details v-else class="row-menu">
                <summary :aria-label="`More actions for ${line.title}`">
                  <i class="pi pi-ellipsis-v" aria-hidden="true" />
                </summary>
                <button type="button" @click="$emit('delete-group', line.groupId)">
                  Delete group
                </button>
              </details>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<script setup>
import Tag from 'primevue/tag'
import ModelCardActions from '@/components/models/ModelCardActions.vue'

defineProps({
  lines: { type: Array, default: () => [] },
  isSelected: { type: Function, default: () => false },
  isStarting: { type: Function, default: () => false },
  isStopping: { type: Function, default: () => false },
})

defineEmits([
  'toggle-selection',
  'start',
  'stop',
  'configure',
  'audio',
  'connect',
  'refresh',
  'delete',
  'delete-group',
])
</script>

<style scoped>
.library-list.table-shell:has(.model-actions__menu[open]),
.library-list.table-shell:has(.model-actions__menu[open]) .table-shell__scroll {
  overflow: visible;
}

.library-list__table {
  width: 100%;
  table-layout: fixed;
}

.library-list__table th {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-weight: 650;
  letter-spacing: 0.025em;
}

.library-list__table th:nth-child(2) {
  width: 12.5rem;
}

.library-list__table th:nth-child(3) {
  width: 7.25rem;
}

.library-list__table th:nth-child(4) {
  width: 5.75rem;
}

.library-list__table th:nth-child(5) {
  width: 17rem;
}

.library-list__table td {
  vertical-align: middle;
}

.library-list__identity {
  display: flex;
  align-items: flex-start;
  gap: 0.55rem;
  min-width: 0;
}

.library-list__identity-text {
  min-width: 0;
}

.library-list__name {
  display: block;
  font-weight: 650;
  font-size: 0.95rem;
  line-height: 1.25;
  overflow-wrap: anywhere;
}

.library-list__repo {
  display: block;
  margin-top: 0.15rem;
  color: var(--text-secondary);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: var(--text-xs);
  line-height: 1.35;
  overflow-wrap: anywhere;
}

.library-list__tasks,
.library-list__runtime-cluster {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.3rem;
  min-width: 0;
}

.library-list__tasks {
  margin-top: 0.35rem;
}

.library-list__variant-count {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  white-space: nowrap;
}

.library-list__row--variant .library-list__name {
  padding-left: 0.85rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.82rem;
  font-weight: 550;
}

.library-list__row.is-running {
  box-shadow: inset 2px 0 0 var(--status-success);
}

.library-list__size {
  color: var(--text-secondary);
  font-size: 0.82rem;
  font-variant-numeric: tabular-nums;
  text-align: right;
  padding-right: 0.75rem;
  white-space: nowrap;
}

.library-list__size strong {
  color: var(--text-primary);
  font-weight: 650;
}

.library-list__size small {
  display: block;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-weight: 400;
}

.library-list__size-heading {
  text-align: right !important;
}

.library-list__actions-heading {
  text-align: left !important;
}

.library-list__actions {
  min-width: 10rem;
  text-align: left;
}

.library-list__actions :deep(.model-actions) {
  margin: 0;
  padding: 0;
  border: 0;
  justify-content: flex-start;
}

.library-list__actions :deep(.model-actions--compact) {
  flex-wrap: nowrap;
}

.library-list__actions :deep(.model-actions--compact .model-actions__primary) {
  flex: 0 0 7.5rem;
  inline-size: 7.5rem;
}

.library-list__select {
  flex: none;
  width: 1rem;
  height: 1rem;
  margin: 0.15rem 0 0;
  accent-color: var(--accent-primary);
}

.row-menu summary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 2rem;
  min-height: 2rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  background: var(--bg-secondary);
  cursor: pointer;
  list-style: none;
}

.row-menu summary::-webkit-details-marker {
  display: none;
}

.row-menu button {
  display: block;
  width: 100%;
  margin-top: 0.25rem;
  padding: 0.35rem 0.6rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  background: var(--bg-secondary);
  color: var(--status-error);
  cursor: pointer;
}

@media (max-width: 1100px) {
  .library-list thead {
    position: absolute;
    width: 1px;
    height: 1px;
    overflow: hidden;
    clip-path: inset(50%);
    white-space: nowrap;
  }

  .library-list__table,
  .library-list__table tbody {
    display: block;
  }

  .library-list__row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas:
      'model state'
      'runtime size'
      'actions actions';
    align-items: start;
    gap: 0.55rem 0.75rem;
    padding: 0.85rem 0.9rem;
    border-bottom: 1px solid var(--border-primary);
  }

  .library-list__row:last-child {
    border-bottom: 0;
  }

  .library-list__row td {
    display: block;
    min-width: 0;
    padding: 0;
    border-bottom: 0;
  }

  .library-list__model {
    grid-area: model;
  }

  .library-list__runtime {
    grid-area: runtime;
  }

  .library-list__state {
    grid-area: state;
    justify-self: end;
    align-self: start;
  }

  .library-list__size {
    grid-area: size;
    text-align: right;
  }

  .library-list__actions {
    grid-area: actions;
    display: flex;
    justify-content: flex-start;
    padding-top: 0.15rem;
  }
}
</style>
