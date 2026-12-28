<template>
  <div :class="rootClasses">
    <PageHeader title="Audio" :description="headerDescription">
      <template #title>
        <component :is="embedded ? 'h2' : 'h1'" class="page-title">Audio</component>
      </template>
      <template #meta>
        <Tag v-if="selectedConfig?.family" :value="selectedConfig.family" severity="secondary" />
        <Tag
          v-if="selectedConfig?.task"
          :value="taskDisplayLabel(selectedConfig.task)"
          severity="info"
        />
        <Tag
          v-if="selectedModel"
          :value="selectedRuntimeState.label"
          :severity="selectedRuntimeState.severity"
        />
        <Tag :value="proxyStatusLabel" :severity="proxyStatusSeverity" />
      </template>
      <template #actions>
        <Button
          icon="pi pi-refresh"
          text
          severity="secondary"
          :loading="refreshing"
          aria-label="Refresh audio models"
          v-tooltip.top="'Refresh'"
          @click="refreshWorkspace"
        />
        <Button
          v-if="selectedModelId"
          label="Configure"
          icon="pi pi-cog"
          size="small"
          severity="secondary"
          outlined
          @click="openConfig"
        />
        <Button
          v-if="selectedModel && !selectedModel.is_active"
          label="Start"
          icon="pi pi-play"
          size="small"
          :loading="starting"
          @click="startSelected()"
        />
      </template>
    </PageHeader>

    <LoadingState v-if="bootLoading" message="Loading audio models…" />

    <EmptyState
      v-else-if="workspaceError && !audioModels.length"
      icon="pi pi-exclamation-circle"
      title="Could not load audio models"
      :description="workspaceError"
    >
      <Button label="Retry" icon="pi pi-refresh" @click="refreshWorkspace" />
    </EmptyState>
    <EmptyState
      v-else-if="audioEngineDisabled"
      icon="pi pi-power-off"
      :title="`${audioEngineLabel} is disabled`"
      description="The audio engine is turned off by a server setting. Enable it and restart Studio before installing audio models."
    >
      <Button label="Open Engines" icon="pi pi-cog" @click="$router.push('/engines')" />
    </EmptyState>
    <EmptyState
      v-else-if="audioEngineMissing"
      icon="pi pi-exclamation-circle"
      :title="`${audioEngineLabel} unavailable`"
      description="This Studio build does not expose an audio engine. Enable or install an audio engine on the Engines page before adding audio models."
    >
      <Button label="Open Engines" icon="pi pi-cog" @click="$router.push('/engines')" />
    </EmptyState>
    <EmptyState
      v-else-if="!audioModels.length"
      icon="pi pi-volume-up"
      title="No audio models installed"
      description="Download an audio model to transcribe files or generate speech and music."
    >
      <Button label="Search models" icon="pi pi-search" @click="$router.push('/search')" />
      <Button
        label="Engines"
        icon="pi pi-cog"
        severity="secondary"
        outlined
        @click="$router.push('/engines')"
      />
    </EmptyState>

    <template v-else>
      <StateBanner v-if="workspaceError" severity="error" icon="">
        {{ workspaceError }}
        <template #actions>
          <Button label="Retry" size="small" @click="refreshWorkspace" />
        </template>
      </StateBanner>
      <StateBanner v-if="configError" severity="error" icon="">
        {{ configError }}
        <template #actions>
          <Button label="Retry configuration" size="small" @click="refreshWorkspace" />
        </template>
      </StateBanner>
      <StateBanner v-if="contractError" severity="error" icon="">
        {{ contractError }}
        <template #actions>
          <Button label="Retry capabilities" size="small" @click="loadWorkspaceData(true)" />
        </template>
      </StateBanner>
      <StateBanner
        v-if="driftWarnings.length"
        severity="warning"
        role="status"
        class="contract-drift"
      >
        <details>
          <summary>Engine contract drift ({{ driftWarnings.length }})</summary>
          <ul>
            <li v-for="(warning, index) in driftWarnings" :key="`drift-${index}`">
              {{ warning }}
            </li>
          </ul>
        </details>
      </StateBanner>
      <StateBanner v-if="contractValidationHint" severity="info" role="status">
        {{ contractValidationHint }}
      </StateBanner>
      <StateBanner v-if="referenceAudioError" severity="error" icon="">
        {{ referenceAudioError }}
        <template #actions>
          <Button
            label="Retry reference audio"
            size="small"
            @click="loadReferenceAudio(selectedModelId)"
          />
        </template>
      </StateBanner>
      <StateBanner v-if="modelRegistryError" severity="error" icon="">
        {{ modelRegistryError }}
        <template #actions>
          <Button label="Retry request fields" size="small" @click="retryModelRegistry" />
        </template>
      </StateBanner>

      <PageSection
        variant="compact"
        title="Model context"
        description="The model, engine build, and API id this workspace runs against."
      >
        <div class="audio-model-bar">
          <Select
            v-model="selectedModelId"
            :options="modelOptions"
            optionLabel="label"
            optionValue="value"
            placeholder="Select an audio model"
            class="audio-model-dropdown"
            aria-label="Audio model"
          />
          <code v-if="inferenceModelId" class="param-key-hint" :title="'API model id'">{{
            inferenceModelId
          }}</code>
          <code
            v-if="contractEngineVersion"
            class="param-key-hint"
            data-testid="audio-engine-version"
            >{{ audioEngineLabel }} {{ contractEngineVersion }}</code
          >
        </div>
        <PageToolbar v-if="needsReferenceHint" plain label="Reference audio">
          <template #summary>
            <span v-if="!referenceAudioOptions.length">No reference audio yet.</span>
            <span v-else>{{ referenceAudioOptions.length }} reference clips available.</span>
          </template>
          <template #actions>
            <Button
              label="Add reference audio"
              size="small"
              severity="secondary"
              :loading="referenceAudioUploading"
              @click="openReferenceUpload"
            />
            <input
              ref="referenceUploadInput"
              type="file"
              accept=".wav,audio/wav,audio/*"
              class="sr-only"
              aria-label="Reference audio file"
              @change="onReferenceAudioSelected"
            />
          </template>
        </PageToolbar>
      </PageSection>

      <SectionTabs
        v-model="activeTab"
        :items="visibleTabs"
        id-prefix="audio"
        single-panel
        variant="pills"
        responsive-grid
        aria-label="Audio tasks"
      />

      <StateBanner
        v-if="selectedModel && !selectedModel.is_active && !selectedRuntimeState.actionable"
        severity="warning"
      >
        Start this model and wait for a verified running state before inference.
      </StateBanner>

      <div
        :id="`audio-panel-${activeTab}`"
        role="tabpanel"
        :aria-labelledby="`audio-tab-${activeTab}`"
        tabindex="0"
        class="config-tab-panel audio-task-layout"
      >
        <PageSection :title="taskLabel">
          <StateBanner v-if="jsonValidationErrors.length" severity="error" icon="">
            {{ jsonValidationErrors.join(' ') }}
          </StateBanner>
          <StateBanner v-if="!workspaceFields.length && !modelRegistryError" severity="info">
            The active engine has not provided request fields for this model. Scan the model in
            Configure to discover its inputs.
            <template #actions>
              <Button label="Open configuration" size="small" @click="openConfig" />
            </template>
          </StateBanner>
          <div v-if="voicePresetNames.length" class="param-field">
            <label class="param-field__label" for="audio-task-voice-preset">Voice preset</label>
            <Select
              input-id="audio-task-voice-preset"
              v-model="selectedVoicePreset"
              :options="voicePresetNames"
              placeholder="Choose a saved voice"
              showClear
              class="param-input"
              :disabled="taskLoading"
              @update:model-value="applyVoicePreset"
            />
            <small class="page-form__hint">
              Saved voices from this model's configuration. Choosing one fills its reference audio.
            </small>
          </div>
          <div v-for="field in primaryWorkspaceFields" :key="field.key" class="param-field">
            <label class="param-field__label" :for="`audio-task-${field.key}`">
              {{ field.label || field.key }}{{ field.required ? ' *' : '' }}
            </label>
            <AudioParamField
              :id="`audio-task-${field.key}`"
              v-model="requestValues[field.key]"
              @update:json="(value) => updateJsonRequestValue(field.key, value)"
              :param="field"
              :options="field.options || []"
              :disabled="taskLoading"
            />
            <small v-if="field.description" class="page-form__hint">{{ field.description }}</small>
          </div>
          <details
            v-if="advancedWorkspaceFields.length"
            class="audio-advanced"
            data-testid="audio-advanced-settings"
          >
            <summary>
              Advanced options
              <span class="audio-advanced__count">{{ advancedWorkspaceFields.length }}</span>
            </summary>
            <div class="audio-advanced__body">
              <div v-for="field in advancedWorkspaceFields" :key="field.key" class="param-field">
                <label class="param-field__label" :for="`audio-task-${field.key}`">
                  {{ field.label || field.key }}{{ field.required ? ' *' : '' }}
                </label>
                <AudioParamField
                  :id="`audio-task-${field.key}`"
                  v-model="requestValues[field.key]"
                  @update:json="(value) => updateJsonRequestValue(field.key, value)"
                  :param="field"
                  :options="field.options || []"
                  :disabled="taskLoading"
                />
                <small v-if="field.description" class="page-form__hint">{{
                  field.description
                }}</small>
              </div>
            </div>
          </details>
          <div class="page-form__actions">
            <p v-if="missingRequiredFields.length" class="page-form__hint" role="status">
              Complete required {{ missingRequiredFields.length === 1 ? 'field' : 'fields' }}:
              {{ missingRequiredFields.join(', ') }}.
            </p>
            <Button
              :label="taskAction"
              icon="pi pi-play"
              :loading="taskLoading"
              :disabled="!canRunTask"
              @click="runSchemaTask"
            />
            <Button
              v-if="taskLoading"
              label="Cancel"
              icon="pi pi-stop"
              size="small"
              severity="secondary"
              outlined
              @click="cancelTask"
            />
          </div>
        </PageSection>
        <AudioResultPanel
          :error="taskError"
          :clips="resultAudioClips"
          :text="taskResult"
          :loading="taskLoading"
          placeholder="Generated audio and text will appear here after you run the task."
          @download="onDownloadClip"
        />
      </div>
    </template>
  </div>
</template>

<script setup>
import { modelRuntimeState, taskLabel as taskDisplayLabel } from '@/utils/modelPresentation'
import { isAudioPackage } from '@/utils/audioModel'
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useConfirm } from 'primevue/useconfirm'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import Select from 'primevue/select'
import EmptyState from '@/components/common/EmptyState.vue'
import LoadingState from '@/components/common/LoadingState.vue'
import PageHeader from '@/components/common/PageHeader.vue'
import PageSection from '@/components/common/PageSection.vue'
import PageToolbar from '@/components/common/PageToolbar.vue'
import SectionTabs from '@/components/common/SectionTabs.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import AudioResultPanel from '@/components/audio/AudioResultPanel.vue'
import AudioParamField from '@/components/audio/AudioParamField.vue'
import { requireSingleConfirmation } from '@/composables/singleConfirm'
import { withheldConfirmation } from '@/composables/actionConfirmation'
import { useModelStore } from '@/stores/models'
import { useEnginesStore } from '@/stores/engines'
import { jsonParamDisplay } from '@/engines/audioParamValues'
import {
  audioInferenceModelId,
  extractAudioClipsFromTaskResult,
  runAudioTask,
  taskKindFromConfig,
} from '@/composables/useAudioInferenceClient'
import {
  audioContract,
  audioContractError,
  audioTaskDefaultsKey,
  fetchAudioContract,
} from '@/composables/useAudioContract'

const route = useRoute()
const router = useRouter()
const toast = useToast()
const confirm = useConfirm()
const modelStore = useModelStore()
const enginesStore = useEnginesStore()

const props = defineProps({
  /** Render inside the Media hub: section heading, no page shell. */
  embedded: { type: Boolean, default: false },
})

const emit = defineEmits(['result'])

const rootClasses = computed(() => [
  'audio-workspace',
  props.embedded ? 'audio-workspace--embedded' : 'page-shell page-shell--relaxed page-shell--wide',
])
const headerDescription = computed(() =>
  props.embedded
    ? 'Run audio tasks on an audio model, then play or download the result. Completed outputs are also saved to Gallery.'
    : 'Run audio tasks on an audio model, then play or download the result.',
)

const ALL_TABS = [
  { id: 'task', label: 'Run task', icon: 'pi pi-play', kinds: ['task'] },
  { id: 'music', label: 'Music', icon: 'pi pi-headphones', kinds: ['music'] },
  { id: 'convert', label: 'Convert', icon: 'pi pi-sync', kinds: ['convert'] },
  { id: 'separate', label: 'Separate', icon: 'pi pi-filter', kinds: ['separate'] },
  { id: 'analyze', label: 'Analyze', icon: 'pi pi-chart-bar', kinds: ['analyze'] },
  { id: 'design', label: 'Design', icon: 'pi pi-palette', kinds: ['design'] },
]

const workspaceError = ref('')
const configError = ref('')
const contractError = ref('')
const referenceAudioError = ref('')
const engineDescriptorsLoaded = ref(false)
const audioEngineDescriptors = computed(() =>
  (enginesStore.engineDescriptors || []).filter((engine) => engine?.ui_kind === 'audio'),
)
const audioEngineDescriptor = computed(() => audioEngineDescriptors.value[0] || null)
const audioEngineId = computed(() => String(audioEngineDescriptor.value?.id || '').trim())
const audioEngineLabel = computed(
  () => String(audioEngineDescriptor.value?.label || '').trim() || 'Audio engine',
)
const audioEngineDisabled = computed(() => audioEngineDescriptor.value?.enabled === false)
const audioEngineMissing = computed(
  () => engineDescriptorsLoaded.value && !audioEngineDescriptor.value,
)
const selectedRuntimeState = computed(() => modelRuntimeState(selectedModel.value))
const bootLoading = ref(true)
const refreshing = ref(false)
const selectedModelId = ref('')
const selectedConfig = ref(null)
const activeTab = ref('task')
const starting = ref(false)

const referenceAudioItems = ref([])
const referenceAudioUploading = ref(false)
const referenceUploadInput = ref(null)
const REFERENCE_AUDIO_MAX_BYTES = 60 * 1024 * 1024
let disposed = false
/** One controller for the generic task run; Cancel aborts the current run. */
let runController = null

const modelRegistry = ref(null)
const modelRegistryError = ref('')
const requestValues = ref({})
const workspaceFields = computed(() => modelRegistry.value?.workspace_request_fields || [])
const primaryWorkspaceFields = computed(() =>
  workspaceFields.value.filter((field) => !field.nested || field.required),
)
const advancedWorkspaceFields = computed(() =>
  workspaceFields.value.filter((field) => field.nested && !field.required),
)
const jsonValidationErrors = computed(() =>
  workspaceFields.value.flatMap((field) => {
    if (field.type !== 'json') return []
    const raw = requestValues.value[field.key]
    if (raw == null || String(raw).trim() === '') return []
    try {
      const parsed = JSON.parse(String(raw))
      if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
        return [`${field.label || field.key} must be a JSON object.`]
      }
    } catch {
      return [`${field.label || field.key} contains invalid JSON.`]
    }
    return []
  }),
)
const voicePresetNames = computed(() =>
  Object.keys(selectedConfig.value?.voice_presets || {}).filter(
    (name) => selectedConfig.value.voice_presets[name],
  ),
)
const selectedVoicePreset = ref('')
const taskLabel = computed(() => visibleTabs.value[0]?.label || 'Run task')
const taskAction = computed(
  () => ({ music: 'Generate', design: 'Generate' })[activeTab.value] || taskLabel.value,
)
const canRunTask = computed(
  () =>
    canRun.value &&
    !modelRegistryError.value &&
    jsonValidationErrors.value.length === 0 &&
    workspaceFields.value.length > 0 &&
    workspaceFields.value.every(
      (field) =>
        !field.required ||
        (requestValues.value[field.key] != null &&
          String(requestValues.value[field.key]).trim() !== ''),
    ),
)
const missingRequiredFields = computed(() =>
  workspaceFields.value
    .filter(
      (field) =>
        field.required &&
        (requestValues.value[field.key] == null ||
          String(requestValues.value[field.key]).trim() === ''),
    )
    .map((field) => field.label || field.key),
)
const taskLoading = ref(false)
const taskError = ref('')
const taskResult = ref('')
/** Shared playable outputs for the generic task form. */
const resultAudioClips = ref([])

const audioModels = computed(() => {
  const engineIds = new Set(
    audioEngineDescriptors.value.map((engine) => String(engine?.id || '').trim()).filter(Boolean),
  )
  const quantizations = modelStore.allQuantizations || []
  return quantizations.filter((model) => {
    if (!engineIds.size) return isAudioPackage(model)
    const engine = String(model?.config?.engine || model?.engine || '').trim()
    const format = String(model?.format || model?.artifact?.format || '').trim()
    return engineIds.has(engine) || engineIds.has(format)
  })
})

const modelOptions = computed(() =>
  audioModels.value.map((m) => ({
    value: m.id,
    label: `${m.display_name || m.base_model_name || m.id} · ${modelRuntimeState(m).label}`,
  })),
)

const selectedModel = computed(
  () => audioModels.value.find((m) => m.id === selectedModelId.value) || null,
)
const selectedModelLabel = computed(() =>
  String(
    selectedModel.value?.display_name ||
      selectedModel.value?.base_model_name ||
      selectedModel.value?.id ||
      selectedModelId.value ||
      '',
  ).trim(),
)

const inferenceModelId = computed(() =>
  audioInferenceModelId(selectedModel.value, selectedConfig.value),
)

const proxyStatus = computed(() => enginesStore.systemStatus?.proxy_status)
const proxyHealthy = computed(() => Boolean(proxyStatus.value?.healthy))
const proxyStatusLabel = computed(() => {
  const name = proxyStatus.value?.backend === 'studio' ? 'Studio proxy' : 'Inference proxy'
  if (!proxyStatus.value || proxyStatus.value.healthy == null) return `${name} status unknown`
  return proxyHealthy.value ? `${name} ready` : `${name} offline`
})
const proxyStatusSeverity = computed(() => {
  if (!proxyStatus.value || proxyStatus.value.healthy == null) return 'secondary'
  return proxyHealthy.value ? 'success' : 'danger'
})

const canRun = computed(() =>
  Boolean(
    selectedRuntimeState.value.actionable &&
    inferenceModelId.value &&
    !contractError.value &&
    !configError.value,
  ),
)

const referenceAudioOptions = computed(() =>
  (referenceAudioItems.value || []).map((item) => ({
    label: item.display_path || item.relative_path || item.path,
    value: item.path,
  })),
)

const contractEngineVersion = computed(() =>
  String(audioContract.value.engine_version || '').trim(),
)

const driftWarnings = computed(() =>
  (audioContract.value.drift_warnings || []).map((warning) => String(warning)).filter(Boolean),
)

function versionParts(value) {
  return String(value || '')
    .trim()
    .replace(/^v/i, '')
    .split(/[.+-]/)
    .map((part) => {
      const parsed = Number.parseInt(part, 10)
      return Number.isFinite(parsed) ? parsed : 0
    })
}

/**
 * Compatibility workstream may add ``validated_through`` / ``engine_supported``
 * to the contract. When it does, a newer engine is a hint, never a block: the
 * payload still drives routing and the engine still runs.
 */
const engineNewerThanValidated = computed(() => {
  const contract = audioContract.value
  if (contract.engine_supported === false) return true
  if (!contract.validated_through) return false
  const engine = versionParts(contract.engine_version)
  const validated = versionParts(contract.validated_through)
  const length = Math.max(engine.length, validated.length)
  for (let index = 0; index < length; index += 1) {
    const enginePart = engine[index] || 0
    const validatedPart = validated[index] || 0
    if (enginePart !== validatedPart) return enginePart > validatedPart
  }
  return false
})

const contractValidationHint = computed(() => {
  if (!engineNewerThanValidated.value) return ''
  const contract = audioContract.value
  const engine = contract.engine_version || 'The active engine'
  const validated = contract.validated_through
    ? ` Studio validated the contract through ${contract.validated_through}.`
    : ''
  return `${audioEngineLabel.value} ${engine} is newer than the contract Studio validated.${validated} Some controls may be incomplete; the engine still runs.`
})

const configuredTask = computed(() =>
  String(selectedConfig.value?.task || '')
    .trim()
    .toLowerCase(),
)
const resultTaskLabel = computed(() => {
  const task = configuredTask.value
  const mapped = taskDisplayLabel(task)
  if (task && mapped && mapped !== task) return mapped
  const tabLabel = taskLabel.value
  if (tabLabel && tabLabel !== 'Run task') return tabLabel
  return task || tabLabel || mapped || ''
})

/**
 * Tab presentation for a configured task. Generic execution renders every task
 * in the schema-driven task form; Speech and transcription task names therefore
 * open the generic ``Run task`` surface, while family surfaces (Music, Convert,
 * Separate, Analyze, Design) keep their presentation label.
 */
function workspaceKindForOperation(task) {
  const presentation = taskKindFromConfig({ task })
  return ['speech', 'transcribe'].includes(presentation) ? 'task' : presentation
}

function familyPresentationTask() {
  const family = String(selectedConfig.value?.family || '')
    .trim()
    .toLowerCase()
  if (!family) return ''
  const tasks = (audioContract.value.family_routing || {})[family]?.tasks || []
  return tasks.find((task) => taskKindFromConfig({ task }) !== 'task') || tasks[0] || ''
}

const modelKind = computed(() => {
  // Contract/model task routing chooses the tab; the configured task is the
  // input, and family routing fills in when a model has no task row yet.
  const task = configuredTask.value || familyPresentationTask()
  return workspaceKindForOperation(task)
})

const visibleTabs = computed(() => {
  const kind = modelKind.value
  const matched = ALL_TABS.filter((tab) => tab.kinds.includes(kind))
  return matched.length ? matched : ALL_TABS.filter((tab) => tab.id === 'task')
})

const needsReferenceHint = computed(() =>
  ['convert', 'separate', 'analyze'].includes(activeTab.value),
)

function openReferenceUpload() {
  referenceUploadInput.value?.click()
}

function formatBytes(bytes) {
  const value = Number(bytes) || 0
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / (1024 * 1024)).toFixed(1)} MB`
}

async function onReferenceAudioSelected(event) {
  const file = event.target.files?.[0]
  event.target.value = ''
  if (!file || !selectedModelId.value) return
  if (file.size > REFERENCE_AUDIO_MAX_BYTES) {
    toast.add({
      severity: 'warn',
      summary: 'Upload too large',
      detail: `Reference WAVs must be ${formatBytes(REFERENCE_AUDIO_MAX_BYTES)} or smaller.`,
      life: 5000,
    })
    return
  }
  referenceAudioUploading.value = true
  try {
    await modelStore.uploadReferenceAudio(selectedModelId.value, file)
    await loadReferenceAudio(selectedModelId.value)
    toast.add({ severity: 'success', summary: 'Reference audio uploaded', life: 3000 })
  } catch (error) {
    toast.add({
      severity: 'error',
      summary: 'Upload failed',
      detail: error?.response?.data?.detail || error?.message || String(error),
      life: 5000,
    })
  } finally {
    referenceAudioUploading.value = false
  }
}

async function loadReferenceAudio(modelId) {
  referenceAudioError.value = ''
  if (modelId !== selectedModelId.value) return
  if (!modelId) return
  try {
    const items = await modelStore.listReferenceAudio(modelId)
    if (selectedModelId.value === modelId)
      referenceAudioItems.value = Array.isArray(items) ? items : []
  } catch {
    if (selectedModelId.value === modelId)
      referenceAudioError.value =
        'Could not refresh reference audio. Previously loaded choices are retained.'
  }
}

/** Active audio engine id, falling back to the selected model's declared engine. */
function audioEngineForModel(modelId) {
  if (audioEngineId.value) return audioEngineId.value
  const model = audioModels.value.find((item) => item.id === modelId) || selectedModel.value
  return String(model?.config?.engine || model?.engine || model?.format || '').trim()
}

async function loadModelRegistry(modelId) {
  modelRegistry.value = null
  modelRegistryError.value = ''
  if (!modelId) return false
  const engineId = audioEngineForModel(modelId)
  if (!engineId) {
    if (selectedModelId.value === modelId)
      modelRegistryError.value = 'Could not load request fields. Retry before running inference.'
    return false
  }
  try {
    const response = await fetch(
      `/api/models/param-registry?engine=${encodeURIComponent(engineId)}&model_id=${encodeURIComponent(modelId)}`,
    )
    if (!response.ok) {
      if (selectedModelId.value === modelId)
        modelRegistryError.value = 'Could not load request fields. Retry before running inference.'
      return false
    }
    const registry = await response.json()
    if (selectedModelId.value !== modelId) return false
    modelRegistry.value = registry
    return true
  } catch {
    if (selectedModelId.value === modelId)
      modelRegistryError.value =
        'Could not load request fields. Retry before running inference; previously loaded fields were not retained.'
    return false
  }
}

async function retryModelRegistry() {
  const modelId = selectedModelId.value
  if (!modelId) return
  const loaded = await loadModelRegistry(modelId)
  if (loaded && selectedModelId.value === modelId) initializeRequestValues(selectedConfig.value)
}

async function loadWorkspaceData(force = false) {
  const descriptorRequest =
    typeof enginesStore.fetchEngineDescriptors === 'function'
      ? enginesStore.fetchEngineDescriptors()
      : Promise.resolve([])
  const results = await Promise.allSettled([
    modelStore.fetchModels(),
    enginesStore.fetchSystemStatus(),
    fetchAudioContract({ force }),
    descriptorRequest,
  ])
  engineDescriptorsLoaded.value = results[3].status === 'fulfilled'
  workspaceError.value =
    results[0].status === 'rejected'
      ? 'Could not refresh audio models. Check the connection and try again.'
      : ''
  contractError.value = audioContractError.value
    ? audioContractError.value
    : results[2].status === 'rejected'
      ? 'Audio capabilities could not be loaded. Retry before running inference.'
      : ''
}

async function refreshWorkspace() {
  refreshing.value = true
  try {
    await loadWorkspaceData(true)
    const modelId = selectedModelId.value
    if (modelId) {
      await Promise.all([
        modelStore
          .getModelConfig(modelId)
          .then((cfg) => {
            if (selectedModelId.value === modelId) {
              selectedConfig.value = cfg
              configError.value = ''
            }
          })
          .catch(() => {
            if (selectedModelId.value === modelId)
              configError.value =
                'Could not load the model configuration. Retry before running inference.'
          }),
        loadReferenceAudio(modelId),
        loadModelRegistry(modelId),
      ])
      if (selectedModelId.value === modelId) initializeRequestValues(selectedConfig.value)
    }
  } finally {
    refreshing.value = false
  }
}

watch(selectedModelId, async (id) => {
  abortAllRuns()
  referenceAudioItems.value = []
  referenceAudioError.value = ''
  selectedConfig.value = null
  configError.value = ''
  requestValues.value = {}
  modelRegistry.value = null
  modelRegistryError.value = ''
  clearOutputs()
  if (!id) return
  try {
    const [cfg] = await Promise.all([
      modelStore.getModelConfig(id),
      loadReferenceAudio(id),
      loadModelRegistry(id),
    ])
    if (selectedModelId.value !== id) return
    selectedConfig.value = cfg
    const kind = modelKind.value
    if (!route.query.tab || !visibleTabs.value.some((t) => t.id === route.query.tab)) {
      activeTab.value = kind
    } else if (!visibleTabs.value.some((t) => t.id === activeTab.value)) {
      activeTab.value = visibleTabs.value[0]?.id || kind
    }
    initializeRequestValues(selectedConfig.value)
  } catch (error) {
    if (selectedModelId.value !== id) return
    configError.value = 'Could not load the model configuration. Retry before running inference.'
    toast.add({
      severity: 'error',
      summary: 'Failed to load config',
      detail: error?.message || String(error),
      life: 4000,
    })
  }
})

watch(
  () => route.query,
  (query) => {
    if (query.model && audioModels.value.some((m) => m.id === query.model)) {
      selectedModelId.value = query.model
    }
    if (query.tab && ALL_TABS.some((t) => t.id === query.tab)) {
      activeTab.value = query.tab
    }
  },
  { immediate: true },
)

watch(visibleTabs, (tabs) => {
  if (!tabs.some((t) => t.id === activeTab.value)) {
    activeTab.value = tabs[0]?.id || 'task'
  }
})

watch([selectedModelId, activeTab], ([model, tab]) => {
  if (!model) return
  const nextQuery = { ...route.query, model, tab }
  if (route.query.model === model && route.query.tab === tab) return
  router.replace({ query: nextQuery })
})

watch(activeTab, () => {
  taskError.value = ''
})

onMounted(async () => {
  bootLoading.value = true
  try {
    await loadWorkspaceData()

    if (route.query.model) {
      selectedModelId.value = String(route.query.model)
    } else if (!selectedModelId.value && audioModels.value.length) {
      const running = audioModels.value.find((m) => m.is_active)
      selectedModelId.value = running?.id || audioModels.value[0].id
    }
    if (route.query.tab && ALL_TABS.some((t) => t.id === route.query.tab)) {
      activeTab.value = String(route.query.tab)
    }
  } finally {
    bootLoading.value = false
  }
})

onUnmounted(() => {
  disposed = true
  abortAllRuns()
  clearResultAudio()
})

function clearResultAudio() {
  for (const clip of resultAudioClips.value) {
    if (clip?.url) URL.revokeObjectURL(clip.url)
  }
  resultAudioClips.value = []
}

function publishAudioClips(clips) {
  if (disposed) return
  clearResultAudio()
  resultAudioClips.value = (clips || []).map((clip) => ({
    ...clip,
    url: URL.createObjectURL(clip.blob),
  }))
}

function beginRun() {
  runController?.abort()
  const controller = new AbortController()
  runController = controller
  return controller
}

function runWasCancelled(controller) {
  return disposed || controller.signal.aborted || runController !== controller
}

function finishRun(controller) {
  if (runController !== controller) return false
  runController = null
  return true
}

function abortAllRuns() {
  if (!runController) return
  runController.abort()
  runController = null
  taskLoading.value = false
}

function cancelTask() {
  if (!runController) return
  runController.abort()
  runController = null
  taskLoading.value = false
}

function setTaskResult(result, { defaultFilename = 'audio.wav' } = {}) {
  taskResult.value = ''
  if (result == null) {
    clearResultAudio()
    return { clips: [], meta: null }
  }

  const { clips, meta } = extractAudioClipsFromTaskResult(result)
  const published = clips.map((clip) =>
    clip.id === 'audio' ? { ...clip, filename: defaultFilename } : clip,
  )
  publishAudioClips(published)

  if (clips.length && meta) {
    // Keep timing / text / segments, omit giant base64 payloads.
    taskResult.value = JSON.stringify(meta, null, 2)
  } else if (!clips.length) {
    taskResult.value = typeof result === 'string' ? result : JSON.stringify(result, null, 2)
  }
  return { clips: published, meta }
}

/** Build the persisted-result event from one completed audio task run. */
function buildResultEvent({ clips, meta }, input) {
  const total = clips.length
  return {
    clips: clips.map((clip, index) => ({
      blob: clip.blob,
      filename: clip.filename || 'audio.wav',
      label:
        total > 1
          ? clip.label || `${resultTaskLabel.value || 'Audio'} ${index + 1}`
          : resultTaskLabel.value || clip.label || 'Audio result',
      sample_rate: clip.sample_rate ?? meta?.sample_rate ?? null,
      channels: clip.channels ?? meta?.channels ?? null,
    })),
    meta: meta || null,
    model_id: selectedModelId.value || null,
    model_label: selectedModelLabel.value || null,
    task: configuredTask.value || null,
    task_label: resultTaskLabel.value || null,
    input: input && typeof input === 'object' ? input : null,
  }
}

function onDownloadClip(clip) {
  downloadBlob(clip?.blob, clip?.filename || 'audio.wav')
}

function clearOutputs() {
  taskError.value = ''
  taskResult.value = ''
  clearResultAudio()
}

function openConfig() {
  if (!selectedModelId.value) return
  router.push({ name: 'model-config', params: { id: selectedModelId.value } })
}

function formatStartError(error) {
  const detail = error?.response?.data?.detail
  if (detail && typeof detail === 'object' && !Array.isArray(detail)) {
    return detail.message || detail.code || String(error)
  }
  return detail || error?.message || String(error)
}

async function startSelected(confirmation = null) {
  if (!selectedModelId.value) return
  starting.value = true
  try {
    await modelStore.startModel(selectedModelId.value, confirmation)
    await modelStore.fetchModels()
    toast.add({ severity: 'success', summary: 'Model starting', life: 2500 })
  } catch (error) {
    const withheld = !confirmation ? withheldConfirmation(error) : null
    if (withheld) {
      // An earlier start may still take effect; the backend withholds a
      // repeat until this exact operation and state are confirmed.
      await modelStore.fetchModels().catch(() => {})
      requireSingleConfirmation(confirm, {
        header: 'Confirm model start',
        message: `${withheld.message} Start this model again?`,
        icon: 'pi pi-exclamation-triangle',
        accept: () =>
          startSelected({
            confirm_operation_id: withheld.confirm_operation_id,
            confirm_state: withheld.confirm_state,
          }),
      })
      return
    }
    toast.add({
      severity: 'error',
      summary: 'Start failed',
      detail: formatStartError(error),
      life: 5000,
    })
  } finally {
    starting.value = false
  }
}

async function runTask(input, { defaultFilename = 'audio.wav' } = {}) {
  if (taskLoading.value) return
  taskError.value = ''
  setTaskResult(null)
  taskLoading.value = true
  const controller = beginRun()
  try {
    const result = await runAudioTask({
      modelId: inferenceModelId.value,
      task: configuredTask.value,
      input,
      signal: controller.signal,
    })
    if (runWasCancelled(controller)) return
    const normalized = setTaskResult(result, { defaultFilename })
    emit('result', buildResultEvent(normalized, input))
  } catch (error) {
    if (runWasCancelled(controller) || error?.name === 'AbortError') return
    taskError.value = error?.message || String(error)
  } finally {
    if (finishRun(controller)) taskLoading.value = false
  }
}

const VOICE_PRESET_FIELDS = ['voice_ref', 'reference_text', 'voice_id']

function requestFieldDefault(field, config = selectedConfig.value) {
  const defaultsKey =
    modelRegistry.value?.request_defaults_key || audioTaskDefaultsKey(selectedConfig.value?.task)
  const defaults = config?.[defaultsKey] || {}
  return (
    (field.nested ? defaults.options?.[field.key] : defaults[field.key]) ?? field.default ?? null
  )
}

function resetVoicePresetFields() {
  for (const field of workspaceFields.value) {
    if (VOICE_PRESET_FIELDS.includes(field.key)) {
      requestValues.value[field.key] = requestFieldDefault(field)
    }
  }
}

function applyVoicePreset(name) {
  resetVoicePresetFields()
  const preset = name ? selectedConfig.value?.voice_presets?.[name] : null
  if (!preset || typeof preset !== 'object') return
  if (preset.voice_ref != null) requestValues.value.voice_ref = preset.voice_ref
  if (preset.reference_text != null) requestValues.value.reference_text = preset.reference_text
  if (preset.voice_id != null) requestValues.value.voice_id = preset.voice_id
}

function initializeRequestValues(config) {
  requestValues.value = Object.fromEntries(
    workspaceFields.value.map((field) => {
      const value = requestFieldDefault(field, config)
      return [field.key, field.type === 'json' ? jsonParamDisplay(value) : value]
    }),
  )
  const configuredDefault = String(config?.default_voice_preset || '')
  selectedVoicePreset.value = voicePresetNames.value.includes(configuredDefault)
    ? configuredDefault
    : ''
  if (selectedVoicePreset.value) applyVoicePreset(selectedVoicePreset.value)
}

function updateJsonRequestValue(key, raw) {
  requestValues.value[key] = raw ?? ''
}

function runSchemaTask() {
  if (jsonValidationErrors.value.length) {
    taskError.value = jsonValidationErrors.value.join(' ')
    return
  }
  if (!canRunTask.value) return
  const input = {}
  for (const field of workspaceFields.value) {
    let value = requestValues.value[field.key]
    if (value == null || value === '') continue
    if (field.type === 'json' && String(value).trim() === '') continue
    if (field.type === 'json') value = JSON.parse(String(value))
    if (field.nested) (input.options ||= {})[field.key] = value
    else input[field.key] = value
  }
  // Voice presets may own request keys the engine does not declare as form
  // fields (for example a packaged voice id). Forward those preset-owned
  // values instead of dropping them with the undeclared field set.
  const declaredKeys = new Set(workspaceFields.value.map((field) => field.key))
  for (const [key, value] of Object.entries(requestValues.value)) {
    if (declaredKeys.has(key) || value == null || value === '') continue
    input[key] = value
  }
  return runTask(input)
}

function downloadBlob(blob, name) {
  if (!blob) return
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  URL.revokeObjectURL(url)
}
</script>

<style scoped>
.audio-workspace--embedded {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg, 1rem);
  min-width: 0;
}

.audio-workspace--embedded :deep(.page-header .page-title) {
  font-size: var(--text-xl);
}

.audio-model-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.65rem;
}

.audio-model-dropdown {
  flex: 1 1 16rem;
  min-width: 12rem;
}

.audio-advanced {
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 55%, transparent);
}

.audio-advanced > summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.6rem 0.75rem;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 600;
  cursor: pointer;
}

.audio-advanced__count {
  color: var(--text-muted);
  font-size: var(--text-xs);
  font-weight: 500;
}

.audio-advanced__body {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
  padding: 0 0.75rem 0.75rem;
}

/* The two-column task layout is an audio-specific exception: the engine form
   and its result panel read as a pair on desktop and stack on narrow screens. */
@media (min-width: 900px) {
  .audio-task-layout {
    display: grid;
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
    align-items: start;
    gap: 0.75rem;
  }
  .audio-task-layout > * {
    min-width: 0;
  }
}

.audio-transcript {
  max-height: 20rem;
  margin: 0;
  padding: 0.75rem;
  overflow: auto;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 65%, transparent);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: var(--text-sm);
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
}

.contract-drift details {
  min-width: 0;
}

.contract-drift summary {
  cursor: pointer;
}

.contract-drift ul {
  margin: 0.35rem 0 0;
  padding-left: 1.1rem;
}

:deep(.page-empty__actions) {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

@media (max-width: 768px) {
  .audio-model-dropdown {
    flex: 1 1 100%;
    min-width: 0;
    max-width: none;
  }
}
</style>
