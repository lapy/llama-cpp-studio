<template>
  <form
    class="request-filters"
    role="search"
    aria-label="Request filters"
    @submit.prevent="emit('apply')"
  >
    <PageToolbar
      :class="[
        'request-filters__bar compact-toolbar',
        { 'request-filters__bar--filters-open': advancedOpen },
      ]"
      label="Request filters"
    >
      <template #search>
        <div class="compact-field compact-field--wide">
          <label class="compact-label sr-only" for="request-filter-search">Search requests</label>
          <input
            id="request-filter-search"
            v-model="search"
            class="field"
            placeholder="Search ID, alias, path or key"
          />
        </div>
      </template>
      <div class="compact-field compact-field--wide">
        <label class="compact-label sr-only" for="request-filter-model">Model</label>
        <input
          id="request-filter-model"
          v-model="model"
          class="field"
          placeholder="Resolved model ID"
        />
      </div>
      <div class="compact-field">
        <label class="compact-label sr-only" for="request-filter-key">Client key</label>
        <select id="request-filter-key" v-model="keyId" class="field">
          <option value="">All clients</option>
          <option v-for="key in keys" :key="key.id" :value="key.id">{{ key.name }}</option>
          <option value="anonymous">Anonymous</option>
          <option value="internal">Studio</option>
        </select>
      </div>
      <div class="compact-field">
        <label class="compact-label sr-only" for="request-filter-state">State</label>
        <select id="request-filter-state" v-model="state" class="field">
          <option value="">All states</option>
          <option v-for="option in states" :key="option" :value="option">{{ option }}</option>
        </select>
      </div>
      <div class="compact-field">
        <label class="compact-label sr-only" for="request-filter-outcome">Outcome</label>
        <select id="request-filter-outcome" v-model="outcome" class="field">
          <option value="">All outcomes</option>
          <option value="4xx">HTTP 4xx</option>
          <option value="5xx">HTTP 5xx</option>
          <option value="errors">All HTTP 4xx / 5xx</option>
        </select>
      </div>
      <div class="compact-field compact-field--narrow">
        <label class="compact-label sr-only" for="request-filter-status">HTTP status</label>
        <input
          id="request-filter-status"
          v-model="status"
          class="field"
          type="number"
          min="100"
          max="599"
          placeholder="Any"
        />
      </div>
      <template #actions>
        <Button
          class="request-filters__toggle"
          :label="advancedOpen ? 'Hide filters' : 'Filters'"
          icon="pi pi-filter"
          size="small"
          severity="secondary"
          outlined
          :aria-expanded="advancedOpen ? 'true' : 'false'"
          @click="advancedOpen = !advancedOpen"
        />
        <Button label="Apply" size="small" :loading="loading" @click="emit('apply')" />
        <Button
          v-if="dirty"
          label="Reset"
          size="small"
          severity="secondary"
          text
          :disabled="!dirty"
          @click="emit('reset')"
        />
      </template>
    </PageToolbar>
  </form>
</template>

<script setup>
import { computed, ref } from 'vue'
import Button from 'primevue/button'
import PageToolbar from '@/components/common/PageToolbar.vue'

const props = defineProps({
  filters: { type: Object, required: true },
  keys: { type: Array, default: () => [] },
  states: { type: Array, default: () => [] },
  loading: { type: Boolean, default: false },
})
const emit = defineEmits(['apply', 'reset', 'update:filter'])
const advancedOpen = ref(false)
function bindFilter(key) {
  return computed({
    get: () => props.filters[key],
    set: (value) => emit('update:filter', key, value),
  })
}
const search = bindFilter('search')
const model = bindFilter('model')
const keyId = bindFilter('key_id')
const state = bindFilter('state')
const outcome = bindFilter('outcome')
const status = bindFilter('status')
const dirty = computed(() => Object.values(props.filters).some((value) => value !== ''))
</script>

<style scoped>
.request-filters {
  min-width: 0;
  margin: 0;
}

/* The search field keeps a stable reading width; the fields share the rest
   of the row and Apply/Reset stay at the end of the form. */
.request-filters :deep(.page-toolbar__group) {
  flex: 1 1 0;
  min-width: 0;
}

@media (min-width: 641px) {
  .request-filters__bar.compact-toolbar {
    flex-direction: row;
    align-items: center;
  }

  .request-filters :deep(.page-toolbar__search) {
    flex: 0 1 18rem;
    min-width: 12rem;
  }

  .request-filters :deep(.page-toolbar__actions) {
    flex: 0 0 auto;
    flex-wrap: nowrap;
    margin-left: 0;
  }

  .request-filters__toggle {
    display: none;
  }
}

@media (max-width: 1100px) {
  .request-filters__bar {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    width: 100%;
    gap: 0.4rem;
    padding: 0.45rem;
  }

  .request-filters__bar :deep(.page-toolbar__search) {
    flex: 1 1 5rem;
    width: auto;
    min-width: 0;
  }

  .request-filters__bar :deep(.compact-label) {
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

  .request-filters__bar :deep(.page-toolbar__group) {
    display: none;
    flex: 1 1 100%;
    order: 2;
    width: 100%;
  }

  .request-filters__bar--filters-open :deep(.page-toolbar__group) {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    align-items: end;
    gap: 0.4rem;
  }

  .request-filters__toggle {
    display: inline-flex;
  }

  .request-filters :deep(.page-toolbar__group) > .compact-field {
    flex: unset;
    width: auto;
    min-width: 0;
  }

  .request-filters__bar :deep(.page-toolbar__actions) {
    flex: 0 0 auto;
    width: auto;
    margin-left: 0;
    flex-wrap: nowrap;
    justify-content: flex-end;
    gap: 0.4rem;
  }
}
</style>
