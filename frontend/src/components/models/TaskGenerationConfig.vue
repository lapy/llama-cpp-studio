<template>
  <PageSection
    id="task-generation-config"
    title="Task generation"
    description="Defaults and task routing for this task-generation model. Task models run through Media or the OpenAI image/video endpoints, not the serving runtime."
    data-testid="task-generation-config"
  >
    <div v-if="loading" class="taskgen-note" role="status">Loading task presets…</div>
    <StateBanner v-else-if="loadError" severity="error" role="alert">
      {{ loadError }}
      <template #actions>
        <Button label="Retry" size="small" outlined @click="loadSchema" />
      </template>
    </StateBanner>

    <template v-else>
      <div class="taskgen-identity">
        <div>
          <span class="taskgen-label">Task model</span>
          <strong>{{ model.display_name || model.name || model.id }}</strong>
        </div>
        <div>
          <span class="taskgen-label">Installed files</span>
          <strong>{{ marker.model_path }}</strong>
          <small
            >{{ marker.files?.length || 0 }} pinned files ·
            {{ formatBytes(model.file_size || 0) }}</small
          >
        </div>
        <div>
          <span class="taskgen-label">Engine</span>
          <strong>{{ currentPreset?.engine_label || marker.engine_id }}</strong>
        </div>
      </div>

      <div class="taskgen-grid">
        <div class="taskgen-field">
          <label for="taskgen-kind">Task kind</label>
          <Select
            input-id="taskgen-kind"
            :model-value="selectedKind"
            :options="kindOptions"
            option-label="label"
            option-value="value"
            :disabled="kindOptions.length < 2"
            @update:model-value="selectKind"
          />
          <small>Kinds without weights at this directory are hidden.</small>
        </div>
        <div class="taskgen-field">
          <label for="taskgen-preset">Preset</label>
          <Select
            input-id="taskgen-preset"
            :model-value="selectedPresetId"
            :options="presetOptions"
            option-label="label"
            option-value="value"
            :disabled="presetOptions.length < 2"
            @update:model-value="selectPreset"
          />
          <small>Only presets that use the installed model directory are offered.</small>
        </div>
        <div class="taskgen-field">
          <label for="taskgen-profile">GPU profile</label>
          <Select
            input-id="taskgen-profile"
            :model-value="selectedGpuProfile"
            :options="gpuProfileOptions"
            option-label="label"
            option-value="value"
            :disabled="gpuProfileOptions.length < 2"
            @update:model-value="setGpuProfile"
          />
          <small>Task jobs evict residents on these GPUs and wait for the lease.</small>
        </div>
        <div class="taskgen-field">
          <label for="taskgen-ref-limit">Reference image limit</label>
          <InputNumber
            input-id="taskgen-ref-limit"
            :model-value="referenceLimit"
            :min="0"
            :max="maxReferenceImages"
            :use-grouping="false"
            :disabled="maxReferenceImages === 0"
            @update:model-value="setReferenceLimit"
          />
          <small>
            {{
              maxReferenceImages === 0
                ? 'This preset does not accept reference images.'
                : `0–${maxReferenceImages}; applies to this model's Media and OpenAI requests.`
            }}
          </small>
        </div>
      </div>

      <div class="taskgen-routing">
        <div>
          <strong>OpenAI image/video endpoints</strong>
          <small>
            When enabled, requests for this model run the selected task preset through
            {{ currentPreset?.engine_label || marker.engine_id }}. When disabled, this model can
            still be used from Media with its defaults below.
          </small>
        </div>
        <ToggleSwitch
          input-id="taskgen-routing"
          :model-value="routingEnabled"
          aria-label="Route OpenAI image and video endpoints through this task model"
          @update:model-value="setRouting"
        />
      </div>

      <PageSection
        title="Default generation parameters"
        heading-tag="h3"
        variant="compact"
        description="Used when a request does not specify the parameter. Request values always win."
      >
        <template #meta>
          <Button
            label="Reset to preset defaults"
            size="small"
            outlined
            :disabled="!currentPreset"
            @click="resetDefaults"
          />
        </template>
        <div v-if="!paramDescriptors.length" class="taskgen-note">
          This preset declares no tunable generation parameters.
        </div>
        <div v-else class="taskgen-params">
          <div v-for="param in paramDescriptors" :key="param.key" class="taskgen-field">
            <label :for="`taskgen-param-${param.key}`">{{ param.label || param.key }}</label>
            <Select
              v-if="param.type === 'enum'"
              :input-id="`taskgen-param-${param.key}`"
              :model-value="valueFor(param)"
              :options="enumOptions(param)"
              option-label="label"
              option-value="value"
              @update:model-value="setParam(param, $event)"
            />
            <ToggleSwitch
              v-else-if="param.type === 'boolean'"
              :input-id="`taskgen-param-${param.key}`"
              :model-value="Boolean(valueFor(param))"
              @update:model-value="setParam(param, $event)"
            />
            <InputNumber
              v-else-if="param.type === 'integer' || param.type === 'number'"
              :input-id="`taskgen-param-${param.key}`"
              :model-value="valueFor(param)"
              :min="param.min ?? undefined"
              :max="param.max ?? undefined"
              :step="param.step ?? (param.type === 'integer' ? 1 : 0.1)"
              :use-grouping="false"
              @update:model-value="setParam(param, $event)"
            />
            <InputText
              v-else
              :id="`taskgen-param-${param.key}`"
              :model-value="valueFor(param) ?? ''"
              :maxlength="param.max_length"
              @update:model-value="setParam(param, $event)"
            />
            <small v-if="param.description">{{ param.description }}</small>
          </div>
        </div>
      </PageSection>

      <div class="taskgen-actions">
        <Button
          label="Open in Media"
          icon="pi pi-sparkles"
          size="small"
          severity="secondary"
          outlined
          :disabled="!currentPreset"
          @click="openInMedia"
        />
        <small>Save first to keep these defaults; Media uses the saved task model values.</small>
      </div>
    </template>
  </PageSection>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import axios from 'axios'
import Button from 'primevue/button'
import InputNumber from 'primevue/inputnumber'
import InputText from 'primevue/inputtext'
import Select from 'primevue/select'
import ToggleSwitch from 'primevue/toggleswitch'

import PageSection from '@/components/common/PageSection.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import { formatLibraryBytes } from '@/utils/libraryPresentation'

const props = defineProps({
  model: { type: Object, required: true },
  config: { type: Object, required: true },
})
const emit = defineEmits(['change'])

const router = useRouter()
const presets = ref([])
const gpuProfiles = ref([])
const loading = ref(true)
const loadError = ref('')

const marker = computed(() => {
  const value = props.model?.task_generation
  return value && typeof value === 'object' ? value : {}
})
const engineId = computed(() => String(marker.value.engine_id || props.config.engine || ''))

const compatiblePresets = computed(() => {
  const target = String(marker.value.model_path || '')
  const engine = engineId.value
  return (presets.value || []).filter(
    (preset) => (preset.engine_id || '') === engine && (!target || preset.model_path === target),
  )
})
const selectedKind = computed(() => {
  const value = Object.keys(props.config.media_task_presets || {})[0]
  return value || String(marker.value.kind || compatiblePresets.value[0]?.kind || '')
})
const kindOptions = computed(() => {
  const seen = new Map()
  for (const preset of compatiblePresets.value) {
    if (!seen.has(preset.kind)) {
      seen.set(preset.kind, { value: preset.kind, label: preset.kind_label || preset.kind })
    }
  }
  return [...seen.values()]
})
const presetOptions = computed(() =>
  compatiblePresets.value
    .filter((preset) => preset.kind === selectedKind.value)
    .map((preset) => ({ value: preset.id, label: preset.label || preset.id })),
)
const selectedPresetId = computed(() => {
  const configured = props.config.media_task_presets?.[selectedKind.value]
  return configured || String(marker.value.preset_id || presetOptions.value[0]?.value || '')
})
const currentPreset = computed(
  () =>
    presets.value.find((preset) => preset.id === selectedPresetId.value) ||
    presets.value.find((preset) => preset.id === marker.value.preset_id) ||
    null,
)
const selectedGpuProfile = computed(() => {
  const configured = props.config.media_task_gpu_profiles?.[selectedKind.value]
  return configured || currentPreset.value?.allowed_gpu_profiles?.[0] || ''
})
const gpuProfileOptions = computed(() => {
  const labels = new Map((gpuProfiles.value || []).map((item) => [item.id, item.label || item.id]))
  return (currentPreset.value?.allowed_gpu_profiles || []).map((id) => ({
    value: id,
    label: labels.get(id) || id,
  }))
})
const paramDescriptors = computed(() => currentPreset.value?.params || [])
const maxReferenceImages = computed(() => Number(currentPreset.value?.max_reference_images || 0))
const referenceLimit = computed(() => {
  const value = props.config.media_task_reference_limit
  if (Number.isInteger(value) && value >= 0) return value
  return maxReferenceImages.value
})
const routingEnabled = computed(() => Boolean(props.config.media_task_handler))

function formatBytes(value) {
  return formatLibraryBytes(value)
}

async function loadSchema() {
  loading.value = true
  loadError.value = ''
  try {
    const { data } = await axios.get('/api/media/presets')
    presets.value = Array.isArray(data?.presets) ? data.presets : []
    gpuProfiles.value = Array.isArray(data?.gpu_profiles) ? data.gpu_profiles : []
  } catch (error) {
    loadError.value =
      error?.response?.data?.detail || error?.message || 'Could not load task presets.'
  } finally {
    loading.value = false
  }
}

function enumOptions(param) {
  return (param.choices || []).map((choice) => ({
    value: choice,
    label: String(choice),
  }))
}

function valueFor(param) {
  const defaults = props.config.media_task_defaults
  if (defaults && Object.prototype.hasOwnProperty.call(defaults, param.key)) {
    return defaults[param.key]
  }
  return param.default
}

function setParam(param, value) {
  const current =
    props.config.media_task_defaults && typeof props.config.media_task_defaults === 'object'
      ? props.config.media_task_defaults
      : {}
  const defaults = { ...current }
  if (value == null) delete defaults[param.key]
  else defaults[param.key] = value
  emit('change', { media_task_defaults: defaults })
}

function resetDefaults() {
  const preset = currentPreset.value
  if (!preset) return
  emit('change', { media_task_defaults: { ...(preset.defaults || {}) } })
}

function applyKindSelection(kind, presetId) {
  const preset =
    compatiblePresets.value.find((item) => item.id === presetId && item.kind === kind) ||
    compatiblePresets.value.find((item) => item.kind === kind)
  if (!preset) return
  const presets = { [kind]: preset.id }
  const allowed = preset.allowed_gpu_profiles || []
  const configured = props.config.media_task_gpu_profiles?.[kind]
  const gpuProfiles = {
    [kind]: allowed.includes(configured) ? configured : allowed[0] || '',
  }
  const previousDefaults =
    props.config.media_task_defaults && typeof props.config.media_task_defaults === 'object'
      ? props.config.media_task_defaults
      : {}
  const defaults = {}
  for (const param of preset.params || []) {
    defaults[param.key] = Object.prototype.hasOwnProperty.call(previousDefaults, param.key)
      ? previousDefaults[param.key]
      : param.default
  }
  let referenceLimit = props.config.media_task_reference_limit
  if (!props.config.media_task_reference_limit && preset.max_reference_images) {
    referenceLimit = preset.max_reference_images
  } else if ((referenceLimit || 0) > preset.max_reference_images) {
    referenceLimit = preset.max_reference_images
  }
  emit('change', {
    media_task_presets: presets,
    media_task_gpu_profiles: gpuProfiles,
    media_task_defaults: defaults,
    ...(referenceLimit !== props.config.media_task_reference_limit
      ? { media_task_reference_limit: referenceLimit }
      : {}),
    ...(routingEnabled.value ? { media_task_handler: engineId.value } : {}),
  })
}

function selectKind(kind) {
  if (!kind || kind === selectedKind.value) return
  applyKindSelection(kind, '')
}

function selectPreset(presetId) {
  if (!presetId) return
  applyKindSelection(selectedKind.value, presetId)
}

function setGpuProfile(value) {
  if (!value) return
  emit('change', {
    media_task_gpu_profiles: {
      ...(props.config.media_task_gpu_profiles || {}),
      [selectedKind.value]: value,
    },
  })
}

function setReferenceLimit(value) {
  emit('change', {
    media_task_reference_limit:
      Number.isInteger(value) && value >= 0 ? value : maxReferenceImages.value,
  })
}

function setRouting(enabled) {
  if (!enabled) {
    emit('change', { media_task_handler: '' })
    return
  }
  const patch = { media_task_handler: engineId.value }
  if (!props.config.media_task_presets?.[selectedKind.value] && currentPreset.value) {
    patch.media_task_presets = { [selectedKind.value]: currentPreset.value.id }
  }
  if (!props.config.media_task_gpu_profiles?.[selectedKind.value] && selectedGpuProfile.value) {
    patch.media_task_gpu_profiles = { [selectedKind.value]: selectedGpuProfile.value }
  }
  emit('change', patch)
}

function openInMedia() {
  const preset = selectedPresetId.value || marker.value.preset_id
  router.push({
    path: '/media',
    query: {
      view: 'generate',
      ...(preset ? { preset } : {}),
      ...(props.model?.id ? { model: props.model.id } : {}),
    },
  })
}

onMounted(loadSchema)
</script>

<style scoped>
.taskgen-identity {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr));
  gap: 0.75rem;
  margin-bottom: 1rem;
}
.taskgen-identity > div {
  display: grid;
  gap: 0.2rem;
  min-width: 0;
}
.taskgen-label {
  color: var(--text-secondary);
  font-size: var(--text-xs);
}
.taskgen-identity strong {
  overflow-wrap: anywhere;
  font-weight: 600;
}
.taskgen-identity small,
.taskgen-field small,
.taskgen-routing small,
.taskgen-actions small {
  display: block;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  line-height: 1.45;
}
.taskgen-grid,
.taskgen-params {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
  gap: 0.85rem 1rem;
}
.taskgen-grid {
  margin-bottom: 1rem;
}
.taskgen-field {
  display: grid;
  align-content: start;
  gap: 0.35rem;
  min-width: 0;
}
.taskgen-field label {
  font-size: var(--text-sm);
  font-weight: 600;
}
.taskgen-routing {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  margin: 0.75rem 0 1rem;
  padding: 0.75rem 0.85rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: var(--bg-surface);
}
.taskgen-routing > div {
  display: grid;
  gap: 0.25rem;
  min-width: 0;
}
.taskgen-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.75rem;
  margin-top: 0.75rem;
}
.taskgen-note {
  color: var(--text-secondary);
  font-size: var(--text-sm);
}
</style>
