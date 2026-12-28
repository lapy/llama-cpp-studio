<template>
  <div class="media-task-handler">
    <div class="page-form__field media-task-handler__field">
      <label class="page-form__label" for="media-task-handler">Media task handler</label>
      <Select
        input-id="media-task-handler"
        aria-label="Media task handler"
        aria-describedby="media-task-handler-hint"
        :pt="{ label: { 'aria-describedby': 'media-task-handler-hint' } }"
        :model-value="currentHandler"
        :options="handlerOptions"
        option-label="label"
        option-value="value"
        option-disabled="disabled"
        @update:model-value="selectHandler"
      />
      <small
        id="media-task-handler-hint"
        :class="[
          'page-form__hint',
          'media-task-handler__hint',
          { 'media-task-handler__hint--warning': selectedUnavailable },
        ]"
      >
        <template v-if="isNone">
          Image and video generation requests forward to the serving engine; use the handler only if
          you want Studio to run one-shot media jobs.
        </template>
        <template v-else-if="selectedUnavailable">
          <strong>{{ selectedName }}</strong> is saved for this model, but it is unavailable.
          {{ selectedOption.status }} Choose None to forward image and video requests to the serving
          engine, or choose an available handler.
        </template>
        <template v-else>
          {{ selectedEndpointText }} run one-shot media jobs on <strong>{{ selectedName }}</strong
          >, evict overlapping LLM servers, and return after the artifact is ready. The serving
          engine is not used for those requests.
        </template>
      </small>
    </div>

    <fieldset
      v-for="(kind, index) in selectedKinds"
      :key="kindKey(kind, index)"
      class="media-task-handler__kind"
    >
      <legend class="media-task-handler__kind-title">{{ kindLabel(kind) }}</legend>
      <div class="media-task-handler__kind-grid">
        <div class="page-form__field">
          <label class="page-form__label" :for="fieldId(kind, index, 'preset')">
            {{ kindLabel(kind) }} preset
          </label>
          <Select
            :input-id="fieldId(kind, index, 'preset')"
            :aria-label="`${kindLabel(kind)} preset`"
            :aria-describedby="kindHintId(kind, index)"
            :pt="{ label: { 'aria-describedby': kindHintId(kind, index) } }"
            :model-value="presetFor(kind)"
            :options="presetOptions(kind)"
            option-label="label"
            option-value="value"
            @update:model-value="(value) => selectPreset(kind, value)"
          />
        </div>
        <div class="page-form__field">
          <label class="page-form__label" :for="fieldId(kind, index, 'gpu-profile')">
            {{ kindLabel(kind) }} GPU profile
          </label>
          <Select
            :input-id="fieldId(kind, index, 'gpu-profile')"
            :aria-label="`${kindLabel(kind)} GPU profile`"
            :aria-describedby="kindHintId(kind, index)"
            :pt="{ label: { 'aria-describedby': kindHintId(kind, index) } }"
            :model-value="profileFor(kind)"
            :options="profileOptions(kind)"
            option-label="label"
            option-value="value"
            @update:model-value="(value) => selectGpuProfile(kind, value)"
          />
        </div>
      </div>
      <small :id="kindHintId(kind, index)" class="page-form__hint">
        Leave both on default to use the handler's first declared preset and GPU profile.
      </small>
    </fieldset>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import Select from 'primevue/select'

import {
  normalizeMediaTaskHandler,
  normalizeMediaTaskOverrides,
} from '@/utils/modelMediaTaskConfig'

const props = defineProps({
  /** Engine descriptors from GET /api/engines; handler options are filtered from them. */
  descriptors: { type: Array, default: () => [] },
  handler: { type: String, default: '' },
  presets: { type: Object, default: () => ({}) },
  gpuProfiles: { type: Object, default: () => ({}) },
})

const emit = defineEmits(['change'])

const NONE_LABEL = 'None — forward image & video endpoints to the serving engine'
const PRESET_DEFAULT_LABEL = 'Default (first preset)'
const PROFILE_DEFAULT_LABEL = 'Default (first profile)'

const currentHandler = computed(() => normalizeMediaTaskHandler(props.handler))
const isNone = computed(() => !currentHandler.value)

function descriptorName(descriptor) {
  return String(descriptor?.label || descriptor?.id || '').trim()
}

function descriptorStatus(descriptor) {
  if (!descriptor) {
    return {
      unavailable: true,
      short: 'unavailable',
      detail: 'No installed engine descriptor currently offers this one-shot task handler.',
    }
  }
  if (descriptor.enabled === false) {
    return {
      unavailable: true,
      short: 'unavailable',
      detail: 'This engine is disabled in this Studio installation.',
    }
  }
  if (descriptor.runnable === false) {
    return {
      unavailable: true,
      short: 'needs active install',
      detail: 'It needs an active install. Activate a version from Engines to use it.',
    }
  }
  if (descriptor.media_task_handler !== true) {
    return {
      unavailable: true,
      short: 'unavailable',
      detail: 'No installed engine descriptor currently offers this one-shot task handler.',
    }
  }
  return { unavailable: false, short: '', detail: '' }
}

function handlerOptionLabel(descriptor, { saved = false } = {}) {
  const name = descriptorName(descriptor) || String(descriptor?.id || '')
  const base = `${name} — one-shot task handler`
  const status = descriptorStatus(descriptor)
  if (!status.unavailable) return base
  return saved ? `${base} (saved, ${status.short})` : `${base} (${status.short})`
}

const handlerOptions = computed(() => {
  const descriptors = Array.isArray(props.descriptors) ? props.descriptors : []
  const options = [
    {
      value: '',
      label: NONE_LABEL,
      name: '',
      available: true,
      status: '',
      descriptor: null,
      disabled: false,
    },
  ]
  for (const descriptor of descriptors) {
    if (!descriptor?.id || descriptor.media_task_handler !== true) continue
    const value = String(descriptor.id)
    const status = descriptorStatus(descriptor)
    options.push({
      value,
      label: handlerOptionLabel(descriptor, {
        saved: value === currentHandler.value && status.unavailable,
      }),
      name: descriptorName(descriptor) || value,
      available: !status.unavailable,
      status: status.detail,
      descriptor,
      disabled: status.unavailable,
    })
  }
  const selected = currentHandler.value
  if (selected && !options.some((option) => option.value === selected)) {
    // Keep a saved handler visible even when its engine is gone, is not
    // installed, or no longer advertises one-shot jobs. None stays selectable
    // so the saved value can always be cleared.
    const descriptor = descriptors.find((item) => String(item?.id || '') === selected) || null
    const status = descriptorStatus(descriptor)
    options.push({
      value: selected,
      label: handlerOptionLabel(descriptor || { id: selected }, { saved: true }),
      name: descriptorName(descriptor) || selected,
      available: false,
      status: status.detail,
      descriptor,
      disabled: true,
      saved: true,
    })
  }
  return options
})

const selectedOption = computed(
  () => handlerOptions.value.find((option) => option.value === currentHandler.value) || null,
)
const selectedUnavailable = computed(() =>
  Boolean(selectedOption.value && !selectedOption.value.available),
)
const selectedName = computed(
  () => selectedOption.value?.name || selectedOption.value?.label || currentHandler.value,
)

const selectedDescriptor = computed(() => selectedOption.value?.descriptor || null)
const selectedKinds = computed(() => {
  const kinds = selectedDescriptor.value?.media_task_kinds
  if (!Array.isArray(kinds)) return []
  return kinds.filter((kind) => kind && typeof kind === 'object' && kind.id)
})

function kindKey(kind, index) {
  return String(kind.id || index)
}

function kindLabel(kind) {
  return String(kind?.label || kind?.id || '')
}

function fieldId(kind, index, suffix) {
  const token = String(kind.id || index).replace(/[^a-zA-Z0-9_-]/g, '-')
  return `media-task-${suffix}-${token}`
}

function kindHintId(kind, index) {
  return `media-task-kind-hint-${String(kind.id || index).replace(/[^a-zA-Z0-9_-]/g, '-')}`
}

const selectedEndpoints = computed(() => {
  const endpoints = []
  for (const kind of selectedKinds.value) {
    const endpoint = typeof kind.endpoint === 'string' ? kind.endpoint.trim() : ''
    if (endpoint && !endpoints.includes(endpoint)) endpoints.push(endpoint)
  }
  return endpoints
})

const selectedEndpointText = computed(() => {
  const endpoints = selectedEndpoints.value
  if (!endpoints.length) return 'Image and video generation requests'
  if (endpoints.length === 1) return endpoints[0]
  return `${endpoints.slice(0, -1).join(', ')} and ${endpoints[endpoints.length - 1]}`
})

function choiceOptions(kind, field, saved, defaultLabel) {
  const declared = Array.isArray(kind?.[field]) ? kind[field] : []
  const options = [{ value: '', label: defaultLabel }]
  for (const choice of declared) {
    if (!choice || typeof choice !== 'object' || !choice.id) continue
    options.push({ value: String(choice.id), label: String(choice.label || choice.id) })
  }
  if (saved && !options.some((option) => option.value === saved)) {
    options.push({ value: saved, label: `${saved} (saved, not offered)` })
  }
  return options
}

function presetFor(kind) {
  const value = props.presets?.[kind.id]
  return typeof value === 'string' ? value : ''
}

function profileFor(kind) {
  const value = props.gpuProfiles?.[kind.id]
  return typeof value === 'string' ? value : ''
}

function presetOptions(kind) {
  return choiceOptions(kind, 'presets', presetFor(kind), PRESET_DEFAULT_LABEL)
}

function profileOptions(kind) {
  return choiceOptions(kind, 'gpu_profiles', profileFor(kind), PROFILE_DEFAULT_LABEL)
}

function emitChange({ handler, presets, gpuProfiles } = {}) {
  emit('change', {
    handler: handler === undefined ? currentHandler.value : normalizeMediaTaskHandler(handler),
    presets:
      presets === undefined
        ? normalizeMediaTaskOverrides(props.presets)
        : normalizeMediaTaskOverrides(presets),
    gpuProfiles:
      gpuProfiles === undefined
        ? normalizeMediaTaskOverrides(props.gpuProfiles)
        : normalizeMediaTaskOverrides(gpuProfiles),
  })
}

function selectHandler(value) {
  const next = normalizeMediaTaskHandler(value)
  if (next === currentHandler.value) return
  // Overrides belong to the previous handler; clear both maps on every change.
  emit('change', { handler: next, presets: {}, gpuProfiles: {} })
}

function selectPreset(kind, value) {
  const presets = { ...normalizeMediaTaskOverrides(props.presets) }
  const id = typeof value === 'string' ? value.trim() : ''
  if (id) presets[kind.id] = id
  else delete presets[kind.id]
  emitChange({ presets })
}

function selectGpuProfile(kind, value) {
  const gpuProfiles = { ...normalizeMediaTaskOverrides(props.gpuProfiles) }
  const id = typeof value === 'string' ? value.trim() : ''
  if (id) gpuProfiles[kind.id] = id
  else delete gpuProfiles[kind.id]
  emitChange({ gpuProfiles })
}
</script>

<style scoped>
.media-task-handler {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  min-width: 0;
}

.media-task-handler__field,
.media-task-handler__kind {
  min-width: 0;
}

.media-task-handler__field,
.media-task-handler__kind-grid > .page-form__field {
  grid-template-columns: minmax(0, 1fr);
}

.media-task-handler__field :deep(.p-select),
.media-task-handler__kind-grid :deep(.p-select) {
  width: 100%;
  min-width: 0;
  max-width: 100%;
}

.media-task-handler__hint {
  max-width: 48rem;
}

.media-task-handler__hint--warning {
  color: var(--status-warning);
}

.media-task-handler__kind {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  margin: 0;
  padding: 0.65rem 0.75rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: var(--bg-surface);
}

.media-task-handler__kind-title {
  padding: 0 0.25rem;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 600;
}

.media-task-handler__kind-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr));
  gap: 0.65rem;
  min-width: 0;
}

@media (max-width: 640px) {
  .media-task-handler__kind {
    padding: 0.6rem;
  }
}
</style>
