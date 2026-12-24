<template>
  <PageSection
    id="config-names"
    title="Names &amp; routing"
    description="Every name this model can answer to, how it is stored, and the control that changes it."
  >
    <div class="names-groups">
      <section class="names-group" aria-labelledby="config-names-client-heading">
        <header class="names-group__header">
          <h3 id="config-names-client-heading" class="page-subheading">Client-facing names</h3>
          <p class="names-group__intro">
            These are the names inference clients send in the <code>model</code> field. Studio keeps
            them at the model level, shared by every engine, and resolves them to its stable runtime
            id.
          </p>
        </header>

        <dl class="names-summary">
          <div class="names-summary__row">
            <dt class="names-summary__term">Primary API name</dt>
            <dd class="names-summary__detail">
              <InputText
                id="config-primary-name"
                :model-value="modelAlias"
                placeholder="e.g. my-app-model"
                class="names-summary__input"
                aria-label="Primary API name"
                @update:model-value="$emit('update:modelAlias', $event)"
              />
              <p class="names-summary__hint">
                <template v-if="primaryName">
                  Published as <code>{{ primaryName }}</code
                  >. Clients send it as the <code>model</code> field; the gateway resolves it to the
                  stable runtime id.
                </template>
                <template v-else>
                  Leave empty to address this model by its stable runtime id. The name clients send
                  as <code>model</code> is published lower-case.
                </template>
              </p>
            </dd>
          </div>

          <div class="names-summary__row">
            <dt class="names-summary__term">Ordinary aliases</dt>
            <dd class="names-summary__detail">
              <span
                v-if="!ordinaryAliases.length"
                class="names-summary__value names-summary__value--muted"
                >No additional ordinary aliases are saved</span
              >
              <span v-else class="names-chips">
                <span v-for="alias in ordinaryAliases" :key="alias.name" class="names-chip">
                  <code>{{ alias.name }}</code>
                  <Button
                    icon="pi pi-times"
                    text
                    rounded
                    size="small"
                    severity="secondary"
                    class="names-remove"
                    :aria-label="`Remove ordinary alias ${alias.name}`"
                    @click="removeAlias(alias)"
                  />
                </span>
              </span>
              <form class="names-summary__alias-form" @submit.prevent="addAlias">
                <InputText
                  v-model="aliasDraft"
                  placeholder="e.g. chat"
                  class="names-summary__input"
                  aria-label="New ordinary alias"
                  @update:model-value="aliasError = ''"
                />
                <Button label="Add alias" icon="pi pi-plus" size="small" type="submit" />
              </form>
              <small v-if="aliasError" class="names-summary__error" role="alert">{{
                aliasError
              }}</small>
              <p class="names-summary__hint">
                Additional client-facing names for the same process. Studio stores them as
                model-level <code>swap_aliases</code> and publishes them lower-case.
              </p>
            </dd>
          </div>
        </dl>

        <div class="names-request-aliases">
          <RequestAliasesEditor
            :model-value="setParamsById"
            :base-name="requestAliasBase"
            @update:model-value="$emit('update:setParamsById', $event)"
            @validity="$emit('validity', $event)"
          />
        </div>
      </section>

      <section
        class="names-group names-group--secondary"
        aria-labelledby="config-names-technical-heading"
      >
        <h3 id="config-names-technical-heading" class="page-subheading">Technical identifiers</h3>
        <p class="names-group__intro">
          Studio-managed ids used in URLs, launch manifests, and runtime state. Inference clients
          never send these, and they cannot be edited here.
        </p>
        <details class="names-idents">
          <summary class="names-idents__summary">
            <span class="names-idents__summary-label">Catalog identity and stable runtime id</span>
            <span class="names-idents__summary-meta">
              <span class="names-idents__summary-hint">Read-only</span>
              <i class="pi pi-chevron-down names-idents__chevron" aria-hidden="true" />
            </span>
          </summary>
          <dl class="names-summary names-summary--details">
            <div class="names-summary__row">
              <dt class="names-summary__term">Catalog identity</dt>
              <dd class="names-summary__detail">
                <span class="names-summary__value">{{ displayName }}</span>
                <code v-if="catalogId" class="names-summary__code">{{ catalogId }}</code>
                <p class="names-summary__hint">
                  Selects this model in Studio, its URLs, and management APIs. Inference clients
                  never send this name.
                </p>
                <RouterLink class="names-summary__link" to="/models">Open in Models</RouterLink>
              </dd>
            </div>

            <div class="names-summary__row">
              <dt class="names-summary__term">Stable runtime id</dt>
              <dd class="names-summary__detail">
                <code v-if="stableRuntimeId" class="names-summary__code">{{
                  stableRuntimeId
                }}</code>
                <span v-else class="names-summary__value names-summary__value--muted"
                  >Assigned the first time this model starts</span
                >
                <p class="names-summary__hint">
                  Identifies the engine process, launch manifests, and runtime state. Studio manages
                  it; it cannot be edited here.
                </p>
              </dd>
            </div>
          </dl>
        </details>
      </section>

      <section
        class="names-group names-group--secondary"
        aria-labelledby="config-names-routing-heading"
      >
        <h3 id="config-names-routing-heading" class="page-subheading">Gateway routing aliases</h3>
        <p class="names-group__intro">
          External Proxy configuration, stored with Proxy settings rather than this model. Proxy
          routing aliases map a client-facing name to one or more targets, including this model's
          names or request defaults; multi-target aliases dispatch round-robin.
        </p>
        <div v-if="routableNames.length" class="names-routing">
          <span class="names-routing__label">Names the gateway can route here</span>
          <span class="names-chips">
            <code v-for="name in routableNames" :key="name" class="names-chip">{{ name }}</code>
          </span>
        </div>
        <p v-else class="names-summary__hint">
          No routable name is published yet. Add a primary API name or start the model to assign its
          stable runtime id.
        </p>
        <div class="names-summary__actions">
          <RouterLink
            class="names-summary__link"
            :to="{ path: '/proxy', query: { tab: 'settings' } }"
            >Open routing settings</RouterLink
          >
        </div>
      </section>
    </div>
  </PageSection>
</template>

<script setup>
import { computed, ref } from 'vue'
import { RouterLink } from 'vue-router'
import Button from 'primevue/button'
import InputText from 'primevue/inputtext'

import PageSection from '@/components/common/PageSection.vue'
import RequestAliasesEditor from '@/components/RequestAliasesEditor.vue'
import { normalizeApiName } from '@/utils/modelPresentation'

const props = defineProps({
  model: { type: Object, required: true },
  stableModelId: { type: String, default: '' },
  modelAlias: { type: String, default: '' },
  swapAliases: { type: Array, default: () => [] },
  setParamsById: { type: Array, default: () => [] },
})

const emit = defineEmits([
  'update:modelAlias',
  'update:swapAliases',
  'update:setParamsById',
  'validity',
])

const aliasDraft = ref('')
const aliasError = ref('')

const displayName = computed(
  () => props.model?.display_name || props.model?.base_model_name || 'This model',
)
const catalogId = computed(() => String(props.model?.id || '').trim())
const stableRuntimeId = computed(() => normalizeApiName(props.stableModelId))
const primaryName = computed(() => normalizeApiName(props.modelAlias))

const ordinaryAliases = computed(() => {
  const seen = new Set()
  const aliases = []
  for (const entry of Array.isArray(props.swapAliases) ? props.swapAliases : []) {
    const name = normalizeApiName(entry)
    if (!name || seen.has(name)) continue
    seen.add(name)
    aliases.push({ name, raw: entry })
  }
  return aliases
})

const requestAliasBase = computed(() => primaryName.value || stableRuntimeId.value)

const requestPresetNames = computed(() => {
  const base = requestAliasBase.value || 'unset-model'
  const seen = new Set()
  for (const row of Array.isArray(props.setParamsById) ? props.setParamsById : []) {
    const suffix = String(row?.sub_id || '').trim()
    const name = suffix ? `${base}:${suffix}` : base
    if (!seen.has(name)) seen.add(name)
  }
  return [...seen]
})

const routableNames = computed(() => {
  const names = [
    primaryName.value,
    stableRuntimeId.value,
    ...ordinaryAliases.value.map((a) => a.name),
  ]
  names.push(...requestPresetNames.value)
  return [...new Set(names.filter(Boolean))]
})

function addAlias() {
  const raw = aliasDraft.value.trim()
  if (!raw) {
    aliasError.value = 'Enter a name before adding an alias.'
    return
  }
  const name = normalizeApiName(raw)
  if (!name) {
    aliasError.value = 'Use at least one letter or number; punctuation alone is not a name.'
    return
  }
  if (name === primaryName.value) {
    aliasError.value = `"${name}" is already the primary API name.`
    return
  }
  if (name === stableRuntimeId.value) {
    aliasError.value = `"${name}" is the stable runtime id and is always routable.`
    return
  }
  if (ordinaryAliases.value.some((alias) => alias.name === name)) {
    aliasError.value = `"${name}" is already an ordinary alias.`
    return
  }
  emit('update:swapAliases', [...props.swapAliases, name])
  aliasDraft.value = ''
  aliasError.value = ''
}

function removeAlias(alias) {
  emit(
    'update:swapAliases',
    props.swapAliases.filter((entry) => normalizeApiName(entry) !== alias.name),
  )
}
</script>

<style scoped>
.names-groups {
  display: grid;
  gap: 1.25rem;
  min-width: 0;
}

.names-group {
  display: grid;
  gap: 0.6rem;
  min-width: 0;
}

.names-group + .names-group {
  padding-top: 1.15rem;
  border-top: 1px solid var(--border-primary);
}

.names-group__header {
  display: grid;
  gap: 0.25rem;
}

.names-group--secondary .page-subheading {
  color: var(--text-secondary);
}

.names-group__intro {
  margin: 0;
  max-width: 72ch;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  line-height: 1.5;
}

.names-group__intro code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  overflow-wrap: anywhere;
}

.names-summary {
  display: grid;
  min-width: 0;
  margin: 0;
}

.names-summary__row {
  display: grid;
  grid-template-columns: minmax(9rem, 0.3fr) minmax(0, 1fr);
  gap: 0.35rem 1.25rem;
  padding: 0.8rem 0;
  border-top: 1px solid var(--border-primary);
}

.names-summary__row:first-child {
  padding-top: 0;
  border-top: 0;
}

.names-summary__row:last-child {
  padding-bottom: 0;
}

.names-summary--details {
  padding: 0 0.85rem 0.85rem;
}

.names-summary--details .names-summary__row {
  padding: 0.7rem 0;
}

.names-summary__term {
  min-width: 0;
  color: var(--text-secondary);
  font-size: var(--text-sm);
  font-weight: 600;
  overflow-wrap: anywhere;
}

.names-summary__detail {
  display: grid;
  gap: 0.35rem;
  min-width: 0;
  margin: 0;
}

.names-summary__value {
  color: var(--text-primary);
  font-weight: 600;
  overflow-wrap: anywhere;
}

.names-summary__value--muted {
  color: var(--text-secondary);
  font-weight: 500;
}

.names-summary__code,
.names-chip {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  overflow-wrap: anywhere;
}

.names-summary__code {
  width: fit-content;
  max-width: 100%;
  padding: 0.1rem 0.4rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  background: var(--bg-surface);
  color: var(--text-primary);
  font-size: var(--text-xs);
}

.names-summary__input {
  width: 100%;
  max-width: 28rem;
}

.names-summary__hint {
  max-width: 72ch;
  margin: 0;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  line-height: 1.5;
}

.names-summary__hint code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  overflow-wrap: anywhere;
}

.names-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  max-width: 100%;
  min-width: 0;
}

.names-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.15rem;
  max-width: 100%;
  min-width: 0;
  padding: 0.05rem 0.15rem 0.05rem 0.4rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  background: var(--bg-surface);
  color: var(--text-primary);
  font-size: var(--text-xs);
}

.names-chip code {
  min-width: 0;
  overflow-wrap: anywhere;
}

.names-remove {
  width: 1.5rem;
  height: 1.5rem;
  padding: 0;
}

.names-summary__alias-form {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  align-items: center;
  max-width: 28rem;
}

.names-summary__alias-form .names-summary__input {
  flex: 1 1 14rem;
  width: auto;
  min-width: 0;
}

.names-summary__error {
  color: var(--status-error);
  font-size: var(--text-xs);
}

.names-summary__actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.25rem 0.75rem;
}

.names-summary__link {
  color: var(--accent-primary);
  font-size: var(--text-sm);
  font-weight: 600;
  text-decoration: none;
}

.names-summary__link:hover {
  text-decoration: underline;
}

.names-request-aliases {
  padding-top: 0.85rem;
  border-top: 1px solid var(--border-primary);
}

.names-request-aliases :deep(h3) {
  font-size: var(--subsection-title-size);
}

.names-idents {
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
}

.names-idents__summary {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.35rem 0.75rem;
  min-height: 2.75rem;
  padding: 0.55rem 0.85rem;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 600;
  list-style: none;
  cursor: pointer;
}

.names-idents__summary::-webkit-details-marker {
  display: none;
}

.names-idents__summary-label {
  min-width: 0;
  overflow-wrap: anywhere;
}

.names-idents__summary-meta {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  color: var(--text-secondary);
}

.names-idents__summary-hint {
  font-size: var(--text-xs);
  font-weight: 500;
}

.names-idents__chevron {
  font-size: 0.75rem;
  transition: transform var(--transition-fast);
}

.names-idents[open] .names-idents__chevron {
  transform: rotate(180deg);
}

.names-routing {
  display: grid;
  gap: 0.35rem;
  min-width: 0;
}

.names-routing__label {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-weight: 600;
}

.names-routing .names-chip {
  padding: 0.1rem 0.4rem;
}

@media (max-width: 640px), (pointer: coarse) {
  .names-summary__link {
    display: inline-flex;
    align-items: center;
    min-height: 2.75rem;
  }
}

@media (max-width: 640px) {
  .names-summary__row {
    grid-template-columns: minmax(0, 1fr);
  }

  .names-idents__summary {
    padding: 0.65rem 0.75rem;
  }

  .names-summary--details {
    padding: 0 0.75rem 0.75rem;
  }
}
</style>
