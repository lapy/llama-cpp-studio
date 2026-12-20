<template>
  <div class="audio-model-config">
    <StateBanner v-if="paramRegistry.scan_error" severity="warning" class="config-scan-message">
      <strong>Engine options could not be loaded.</strong>
      {{ paramRegistry.scan_error }}
      <template #actions>
        <Button
          label="Refresh engine options"
          icon="pi pi-refresh"
          size="small"
          severity="secondary"
          outlined
          :loading="rescanLoading"
          @click="rescanCliParams"
        />
      </template>
    </StateBanner>
    <StateBanner v-else-if="paramRegistry.scan_pending" severity="info" class="config-scan-message">
      <strong>Engine options are not indexed yet.</strong>
      Activate audio.cpp on the Engines page, then refresh.
      <template #actions>
        <Button
          label="Refresh now"
          icon="pi pi-refresh"
          size="small"
          severity="secondary"
          outlined
          :loading="rescanLoading"
          @click="rescanCliParams"
        />
      </template>
    </StateBanner>

    <AudioContractNotice
      :scan-error="paramRegistry.scan_error"
      :scan-pending="paramRegistry.scan_pending"
    />

    <StateBanner
      v-for="(warning, index) in contractDriftWarnings"
      :key="`contract-drift-${index}`"
      severity="warning"
      icon=""
      class="config-scan-message"
    >
      <strong>Engine contract drift.</strong>
      {{ warning }}
    </StateBanner>

    <SectionTabs
      v-if="!hideTabs"
      v-model="internalTab"
      :items="tabs"
      id-prefix="audio-config"
      variant="pills"
      aria-label="Audio configuration sections"
    />

    <!-- Server -->
    <div
      v-show="currentTab === 'server'"
      id="audio-config-panel-server"
      role="tabpanel"
      aria-labelledby="audio-config-tab-server"
      tabindex="0"
      class="config-tab-panel"
    >
      <PageSection
        variant="plain"
        title="Runtime"
        description="Choose the audio engine parameters used when this model starts."
      >
        <div class="config-card">
          <section class="runtime-section" aria-labelledby="audio-runtime-common-title">
            <h3 id="audio-runtime-common-title" class="page-subheading">Common settings</h3>
            <div v-if="commonRuntimeParams.length" class="params-grid section-params">
              <div
                v-for="param in commonRuntimeParams"
                :key="`common-${param.scope}-${param.key}`"
                class="param-field"
                :class="{ 'param-field--unsupported': param.supported === false }"
              >
                <div class="param-field__head">
                  <label
                    :for="`audio-common-${param.scope}-${param.key}`"
                    class="param-field__label"
                  >
                    {{ param.label }}
                    <Tag
                      v-if="param.required && !param.dependency"
                      value="Required"
                      severity="danger"
                    />
                    <Tag
                      v-if="param.supported === false"
                      value="Not in this build"
                      severity="secondary"
                      class="param-supported-tag"
                    />
                    <Tag
                      v-for="tag in dependencyFieldTags(param)"
                      :key="`common-dep-${param.key}-${tag.key}`"
                      :value="tag.label"
                      :severity="tag.severity"
                    />
                    <i
                      v-if="paramHasExtraInfo(param)"
                      class="pi pi-info-circle param-info"
                      v-tooltip.top="paramDescriptionTooltip(param)"
                    />
                  </label>
                </div>
                <AudioParamField
                  :id="`audio-common-${param.scope}-${param.key}`"
                  :param="param"
                  :model-value="audioParamValue(param)"
                  :options="audioParamOptions(param)"
                  :disabled="param.supported === false"
                  @update:model-value="(value) => setAudioParamValue(param, value)"
                  @update:json="(value) => updateAudioJsonParam(param, value)"
                />
                <small
                  v-if="param.install_hint && !audioParamHasExplicitValue(param)"
                  class="param-install-hint"
                  >{{ param.install_hint }}</small
                >
              </div>
            </div>
            <StateBanner v-else severity="info" icon="" class="runtime-empty-message">
              No common runtime settings were found in the current audio.cpp parameter index.
            </StateBanner>
          </section>
          <section
            class="runtime-section runtime-section--advanced"
            aria-labelledby="audio-runtime-parameters-title"
          >
            <div class="runtime-section__head">
              <h3 id="audio-runtime-parameters-title" class="page-subheading">Parameters</h3>
              <div class="toggle-field">
                <ToggleSwitch v-model="showAdvancedRuntime" input-id="audio-runtime-advanced" />
                <label for="audio-runtime-advanced">Show advanced parameters</label>
              </div>
            </div>
            <div v-if="showAdvancedRuntime" class="audio-advanced">
              <div class="config-toolbar__row">
                <span class="p-input-icon-left config-search-wrap">
                  <i class="pi pi-search" aria-hidden="true" />
                  <InputText
                    v-model="serverSearchQuery"
                    type="search"
                    placeholder="Search to add a parameter…"
                    class="config-search-input"
                    aria-label="Search parameters to add"
                  />
                </span>
                <Button
                  v-if="serverSearchQuery"
                  icon="pi pi-times"
                  text
                  rounded
                  severity="secondary"
                  aria-label="Clear search"
                  @click="serverSearchQuery = ''"
                />
                <div class="toggle-field">
                  <ToggleSwitch v-model="hideUnsupportedParams" input-id="audio-hide-unsupported" />
                  <label for="audio-hide-unsupported">Hide unsupported</label>
                </div>
              </div>

              <div v-if="serverSearchQuery.trim()" class="param-tag-cloud-wrap">
                <h4 class="page-subheading">Add parameter</h4>
                <div v-if="advancedSearchTagResults.length" class="param-tag-cloud" role="list">
                  <button
                    v-for="param in advancedSearchTagResults"
                    :key="`tag-${advancedParamId(param)}`"
                    type="button"
                    class="param-search-tag"
                    role="listitem"
                    @click="addAdvancedParam(param)"
                  >
                    <span class="param-search-tag__label">{{ param.label }}</span>
                    <code class="param-search-tag__key">{{ param.key }}</code>
                  </button>
                </div>
                <StateBanner v-else severity="info" icon="">No parameters match.</StateBanner>
              </div>

              <StateBanner v-if="!advancedPaneParams.length" severity="info" icon="">
                Search above to add advanced options. Saved values appear here automatically.
              </StateBanner>
              <div v-else class="params-grid section-params">
                <div
                  v-for="param in advancedPaneParams"
                  :key="`adv-${advancedParamId(param)}`"
                  class="param-field"
                  :class="{ 'param-field--unsupported': param.supported === false }"
                >
                  <div class="param-field__head">
                    <label :for="`audio-${param.scope}-${param.key}`" class="param-field__label">
                      {{ param.label }}
                      <Tag
                        v-if="param.required && !param.dependency"
                        value="Required"
                        severity="danger"
                      />
                      <Tag
                        v-if="param.supported === false"
                        value="Not in this build"
                        severity="secondary"
                        class="param-supported-tag"
                      />
                      <Tag
                        v-for="tag in dependencyFieldTags(param)"
                        :key="`dep-${param.key}-${tag.key}`"
                        :value="tag.label"
                        :severity="tag.severity"
                      />
                      <i
                        v-if="paramHasExtraInfo(param)"
                        class="pi pi-info-circle param-info"
                        v-tooltip.top="paramDescriptionTooltip(param)"
                      />
                    </label>
                    <Button
                      v-if="canRemoveAdvancedParam(param)"
                      type="button"
                      icon="pi pi-times"
                      text
                      rounded
                      severity="secondary"
                      class="param-remove-btn"
                      :aria-label="`Remove ${param.label} from custom parameters`"
                      v-tooltip.top="'Remove from pane (reset to default)'"
                      @click="removeAdvancedParam(param)"
                    />
                  </div>
                  <AudioParamField
                    :id="`audio-${param.scope}-${param.key}`"
                    :param="param"
                    :model-value="audioParamValue(param)"
                    :options="audioParamOptions(param)"
                    :disabled="param.supported === false"
                    @update:model-value="(value) => setAudioParamValue(param, value)"
                    @update:json="(value) => updateAudioJsonParam(param, value)"
                  />
                  <small
                    v-if="param.install_hint && !audioParamHasExplicitValue(param)"
                    class="param-install-hint"
                    >{{ param.install_hint }}</small
                  >
                </div>
              </div>
            </div>
          </section>
        </div>
      </PageSection>
    </div>

    <!-- Assets -->
    <div
      v-show="currentTab === 'assets'"
      id="audio-config-panel-assets"
      role="tabpanel"
      aria-labelledby="audio-config-tab-assets"
      tabindex="0"
      class="config-tab-panel"
    >
      <PageSection
        variant="plain"
        title="Voice assets"
        description="Save voice presets and upload the reference clips that support them."
      >
        <div v-if="supportsVoicePresets" class="config-card">
          <div class="tts-subsection__head">
            <h3 class="page-subheading">Voice presets</h3>
            <Button
              label="Add preset"
              icon="pi pi-plus"
              size="small"
              severity="secondary"
              outlined
              type="button"
              @click="addVoicePreset"
            />
          </div>

          <div class="voice-preset-card voice-preset-defaults param-field">
            <label class="param-field__label" for="audio-default-voice-preset">
              {{
                requiresSessionVoice ? 'Default voice preset (required)' : 'Default voice preset'
              }}
            </label>
            <Select
              input-id="audio-default-voice-preset"
              :model-value="defaultVoicePresetSelection"
              :options="defaultVoicePresetOptions"
              optionLabel="label"
              optionValue="value"
              :placeholder="
                requiresSessionVoice ? 'Required for session prepare' : 'Use Defaults tab values'
              "
              showClear
              class="param-input"
              @update:model-value="setDefaultVoicePresetSelection"
            />
          </div>

          <div v-if="!voicePresetRows.length" class="config-muted-hint">
            {{ emptyVoicePresetsHint }}
          </div>
          <div v-for="row in voicePresetRows" :key="row.id" class="voice-preset-card">
            <div class="voice-preset-card__head">
              <InputText
                :model-value="voicePresetNameDraft(row.name)"
                :aria-label="`Voice preset name for ${row.name}`"
                :aria-invalid="Boolean(voicePresetRenameError(row.name))"
                :aria-describedby="
                  voicePresetRenameError(row.name) ? `voice-preset-error-${row.id}` : undefined
                "
                class="voice-preset-card__name"
                placeholder="preset-name"
                @update:model-value="(value) => setVoicePresetNameDraft(row.name, value)"
                @blur="() => commitVoicePresetRename(row.name)"
              />
              <Button
                icon="pi pi-trash"
                severity="danger"
                text
                rounded
                type="button"
                :aria-label="`Remove voice preset ${row.name}`"
                @click="removeVoicePreset(row.name)"
              />
            </div>
            <small
              v-if="voicePresetRenameError(row.name)"
              :id="`voice-preset-error-${row.id}`"
              class="config-muted-hint"
              role="alert"
              >{{ voicePresetRenameError(row.name) }}</small
            >
            <div class="voice-preset-card__grid">
              <div
                v-for="field in voicePresetFieldDefs"
                :key="`${row.id}-${field.key}`"
                class="param-field"
              >
                <label class="param-field__label" :for="presetFieldId(row, field)">
                  {{ field.label }}
                </label>
                <div v-if="field.type === 'path'" class="reference-path-field">
                  <Select
                    :input-id="presetFieldId(row, field)"
                    :model-value="row.preset[field.key] || ''"
                    :options="referenceAudioPathOptions"
                    optionLabel="label"
                    optionValue="value"
                    placeholder="Choose uploaded clip or type below"
                    showClear
                    editable
                    class="param-input reference-path-field__dropdown"
                    @update:model-value="(value) => setVoicePresetField(row.name, field.key, value)"
                  />
                </div>
                <Textarea
                  v-else-if="field.type === 'textarea'"
                  :id="presetFieldId(row, field)"
                  :model-value="row.preset[field.key] || ''"
                  :placeholder="field.placeholder || ''"
                  rows="2"
                  class="w-full textarea-cli param-input"
                  @update:model-value="(value) => setVoicePresetField(row.name, field.key, value)"
                />
                <Select
                  v-else-if="fieldSelectOptions(field).length"
                  :input-id="presetFieldId(row, field)"
                  :model-value="row.preset[field.key] || ''"
                  :options="fieldSelectOptions(field)"
                  optionLabel="label"
                  optionValue="value"
                  :placeholder="field.placeholder || 'Choose a packaged voice'"
                  showClear
                  editable
                  class="param-input"
                  @update:model-value="(value) => setVoicePresetField(row.name, field.key, value)"
                />
                <InputText
                  v-else-if="field.type !== 'path'"
                  :id="presetFieldId(row, field)"
                  :model-value="row.preset[field.key] || ''"
                  :placeholder="field.placeholder || ''"
                  class="param-input"
                  @update:model-value="(value) => setVoicePresetField(row.name, field.key, value)"
                />
              </div>
            </div>
          </div>
        </div>
        <div class="config-card">
          <AudioReferenceAudio
            ref="referenceAudioRef"
            v-model:items="referenceAudioItems"
            :model-id="modelId"
            :presets="voicePresetRows"
            :supports-voice-presets="supportsVoicePresets"
            @use-in-preset="applyReferenceToPreset"
          />
        </div>
      </PageSection>
    </div>

    <!-- Defaults (+ API reference) -->
    <div
      v-show="currentTab === 'api'"
      id="audio-config-panel-api"
      role="tabpanel"
      aria-labelledby="audio-config-tab-api"
      tabindex="0"
      class="config-tab-panel"
    >
      <PageSection
        variant="plain"
        title="Request defaults"
        description="Values applied to requests that do not provide them."
      >
        <ModelConfigAudioProfiles
          :title="requestDefaultsSectionTitle"
          :endpoint="apiEndpoint"
          :guidance="instructionsPolicyGuidance"
          :profiled="isProfiledAudioModel"
          :groups="requestFieldGroups"
          :resolve-value="requestDefaultValue"
          :resolve-options="fieldSelectOptions"
          :defaults-preview="swapSetParamsPreview"
          :api-example="requestApiExample"
          :model-id="config.model_alias || stableModelId || 'your-model-id'"
          :capabilities="audioRequestCapabilities"
          @update-request-default="applyProfileDefault"
        />
      </PageSection>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import InputText from 'primevue/inputtext'
import ToggleSwitch from 'primevue/toggleswitch'
import Select from 'primevue/select'
import Textarea from 'primevue/textarea'
import SectionTabs from '@/components/common/SectionTabs.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import PageSection from '@/components/common/PageSection.vue'
import AudioParamField from '@/components/audio/AudioParamField.vue'
import AudioContractNotice from '@/components/audio/AudioContractNotice.vue'
import ModelConfigAudioProfiles from '@/components/models/ModelConfigAudioProfiles.vue'
import AudioReferenceAudio from '@/components/audio/AudioReferenceAudio.vue'
import {
  useAudioModelConfig,
  paramDescriptionTooltip,
  dependencyFieldTags,
  paramMatchesSearch,
} from '@/composables/useAudioModelConfig'
import { fetchAudioContract } from '@/composables/useAudioContract'
import { useEnginesStore } from '@/stores/engines'
import { isAudioEngineId } from '@/engines/registry'

const props = defineProps({
  config: {
    type: Object,
    required: true,
  },
  paramRegistry: {
    type: Object,
    required: true,
  },
  stableModelId: {
    type: String,
    default: '',
  },
  modelId: {
    type: String,
    default: '',
  },
  hideTabs: {
    type: Boolean,
    default: false,
  },
  activeTab: {
    type: String,
    default: '',
  },
})

const emit = defineEmits(['rescan-complete'])

const toast = useToast()
const enginesStore = useEnginesStore()

const internalTab = ref('server')
const currentTab = computed(() =>
  props.hideTabs && props.activeTab ? props.activeTab : internalTab.value,
)
const serverSearchQuery = ref('')
const hideUnsupportedParams = ref(true)
const showAdvancedRuntime = ref(false)
const rescanLoading = ref(false)
const referenceAudioItems = ref([])
const referenceAudioRef = ref(null)

const COMMON_RUNTIME_PARAM_ORDER = [
  'family',
  'task',
  'mode',
  'config',
  'weight',
  'backend',
  'device',
  'threads',
  'lazy_load',
]
const COMMON_RUNTIME_PARAM_KEYS = new Set(COMMON_RUNTIME_PARAM_ORDER)
const COMMON_RUNTIME_ORDER = new Map(COMMON_RUNTIME_PARAM_ORDER.map((key, index) => [key, index]))
const COMMON_RUNTIME_SCOPE_PRIORITY = new Map([
  ['model', 0],
  ['process', 1],
  ['load_option', 2],
  ['session_option', 3],
])
const configRef = computed(() => props.config)
const registryRef = computed(() => props.paramRegistry)
const stableIdRef = computed(() => props.stableModelId)
const audioEngineId = computed(() => {
  const configured = String(configRef.value?.engine || '')
  if (isAudioEngineId(configured)) return configured
  return (
    (enginesStore.engineDescriptors || []).find((item) => isAudioEngineId(item.id))?.id ||
    configured
  )
})

const audio = useAudioModelConfig(configRef, registryRef, enginesStore, stableIdRef)

// Drift = engine observations disagree with the Studio operation table.
// Surfaced verbatim; never silently patched over.
const contractDriftWarnings = computed(() =>
  (props.paramRegistry?.contract_drift_warnings || []).map(String),
)

const {
  audioConfigGroups,
  audioRequestCapabilities,
  isProfiledAudioModel,
  requestFieldGroups,
  apiEndpoint,
  requestDefaultsSectionTitle,
  swapSetParamsPreview,
  instructionsPolicyGuidance,
  supportsVoicePresets,
  requiresSessionVoice,
  emptyVoicePresetsHint,
  voicePresetFieldDefs,
  fieldSelectOptions,
  voicePresetRows,
  voicePresetNameDraft,
  setVoicePresetNameDraft,
  commitVoicePresetRename,
  voicePresetRenameError,
  defaultVoicePresetOptions,
  defaultVoicePresetSelection,
  requestApiExample,
  audioParamValue,
  audioParamHasExplicitValue,
  audioParamOptions,
  setAudioParamValue,
  updateAudioJsonParam,
  requestDefaultValue,
  setRequestDefaultValue,
  addVoicePreset,
  removeVoicePreset,
  setVoicePresetField,
  setDefaultVoicePresetSelection,
} = audio

function applyProfileDefault({ field, value }) {
  setRequestDefaultValue(field, value)
}

const tabs = computed(() => [
  { id: 'server', label: 'Runtime', icon: 'pi pi-server' },
  { id: 'assets', label: 'Assets', icon: 'pi pi-folder-open' },
  { id: 'api', label: 'Defaults', icon: 'pi pi-sliders-h' },
])

function paramHasExtraInfo(param) {
  return Boolean(
    param?.description ||
    param?.install_hint ||
    param?.dependency ||
    param?.primary_flag ||
    param?.negative_flag ||
    (param?.flags && param.flags.length) ||
    param?.scope === 'load_option' ||
    param?.scope === 'session_option',
  )
}

const referenceAudioPathOptions = computed(() =>
  referenceAudioItems.value.map((item) => ({
    label: item.display_path || item.relative_path || item.path,
    value: item.path,
  })),
)

function presetFieldId(row, field) {
  return `audio-preset-${row.id}-${field.key}`
}

const commonRuntimeParams = computed(() => {
  const chosen = new Map()
  for (const group of audioConfigGroups.value) {
    for (const param of group.params || []) {
      const scope = param.scope || 'process'
      const commonKey = COMMON_RUNTIME_PARAM_KEYS.has(param.key)
      const modelAsset = scope === 'model' && param.asset_selector
      const required = param.required === true
      if ((!commonKey && !modelAsset && !required) || param.supported === false) continue

      const existing = chosen.get(param.key)
      const existingScope = existing?.scope || 'process'
      const priority = COMMON_RUNTIME_SCOPE_PRIORITY.get(scope) ?? 99
      const existingPriority = COMMON_RUNTIME_SCOPE_PRIORITY.get(existingScope) ?? 99
      if (!existing || priority < existingPriority) {
        chosen.set(param.key, param)
      }
    }
  }
  return [...chosen.values()].sort((a, b) => {
    const aOrder = COMMON_RUNTIME_ORDER.get(a.key)
    const bOrder = COMMON_RUNTIME_ORDER.get(b.key)
    const aRank = aOrder ?? (a.required ? 50 : 99)
    const bRank = bOrder ?? (b.required ? 50 : 99)
    if (aRank !== bRank) return aRank - bRank
    return String(a.label || a.key).localeCompare(String(b.label || b.key))
  })
})

function applyReferenceToPreset({ item, presetName }) {
  setVoicePresetField(presetName, 'voice_ref', item.path)
  if (item.reference_text) {
    setVoicePresetField(presetName, 'reference_text', item.reference_text)
  }
  toast.add({
    severity: 'info',
    summary: 'Preset updated',
    detail: `Set voice_ref on "${presetName}" to ${item.display_path || item.path}. Save configuration to apply.`,
    life: 4500,
  })
}

onMounted(() => {
  // Shared module-level singleton; concurrent callers share one request.
  void fetchAudioContract()
})

watch(currentTab, (tab) => {
  if (tab === 'assets' && props.modelId) void referenceAudioRef.value?.load()
})

const advancedParamKeys = ref([])

function advancedParamId(param) {
  return `${param.scope || 'process'}:${param.key}`
}

const commonParamKeys = computed(() => new Set(commonRuntimeParams.value.map((param) => param.key)))

const advancedCandidateParams = computed(() => {
  const seen = new Set()
  const out = []
  for (const group of audioConfigGroups.value) {
    for (const param of group.params || []) {
      if (commonParamKeys.value.has(param.key)) continue
      const id = advancedParamId(param)
      if (seen.has(id)) continue
      seen.add(id)
      out.push(param)
    }
  }
  return out
})

function advancedParamHasSavedValue(param) {
  if (!audioParamHasExplicitValue(param)) return false
  const value = audioParamValue(param)
  if (value == null || value === '') return false
  if (typeof value === 'number' && Number.isNaN(value)) return false
  if (Array.isArray(value) && value.length === 0) return false
  return true
}

function shouldPinAdvancedParam(param) {
  if (param.dependency || param.required) return true
  return advancedParamHasSavedValue(param)
}

function syncAdvancedParamKeys() {
  const candidates = advancedCandidateParams.value
  const candidateIds = new Set(candidates.map(advancedParamId))
  const next = new Set(advancedParamKeys.value.filter((id) => candidateIds.has(id)))
  for (const param of candidates) {
    if (shouldPinAdvancedParam(param)) next.add(advancedParamId(param))
  }
  advancedParamKeys.value = [...next]
}

watch(
  [advancedCandidateParams, configRef],
  () => {
    syncAdvancedParamKeys()
  },
  { immediate: true, deep: true },
)

const advancedSearchTagResults = computed(() => {
  const q = serverSearchQuery.value
  if (!q.trim()) return []
  const active = new Set(advancedParamKeys.value)
  const out = []
  for (const param of advancedCandidateParams.value) {
    if (active.has(advancedParamId(param))) continue
    if (paramMatchesSearch(param, q, hideUnsupportedParams.value)) out.push(param)
    if (out.length >= 100) break
  }
  return out
})

const advancedPaneParams = computed(() => {
  const byId = new Map(
    advancedCandidateParams.value.map((param) => [advancedParamId(param), param]),
  )
  return advancedParamKeys.value.map((id) => byId.get(id)).filter(Boolean)
})

function addAdvancedParam(param) {
  const id = advancedParamId(param)
  if (advancedParamKeys.value.includes(id)) return
  advancedParamKeys.value = [...advancedParamKeys.value, id]
  serverSearchQuery.value = ''
}

function canRemoveAdvancedParam(param) {
  return !(param.dependency || param.required)
}

function removeAdvancedParam(param) {
  const id = advancedParamId(param)
  advancedParamKeys.value = advancedParamKeys.value.filter((key) => key !== id)
  setAudioParamValue(param, null)
}

async function rescanCliParams() {
  rescanLoading.value = true
  try {
    const data = await enginesStore.scanEngineParams(audioEngineId.value, null, {
      modelId: props.modelId || undefined,
    })
    const profileFailed = Boolean(data?.profile_scan_error)
    if (data?.ok && !profileFailed) {
      toast.add({
        severity: 'success',
        summary: 'Parameters scanned',
        detail: props.modelId
          ? `Indexed engine options and refreshed this model's session/request profile. Open the progress card for the help scan log.`
          : `Indexed ${data.param_count ?? 0} options for audio.cpp. Open the progress card for the help scan log.`,
        life: 3500,
      })
      emit('rescan-complete')
    } else {
      toast.add({
        severity: 'warn',
        summary: 'Scan failed',
        detail: data?.profile_scan_error || data?.scan_error || 'Unknown error',
        life: 6000,
      })
      if (data?.ok) emit('rescan-complete')
    }
  } catch (error) {
    toast.add({
      severity: 'error',
      summary: 'Scan failed',
      detail: error?.message || String(error),
      life: 5000,
    })
  } finally {
    rescanLoading.value = false
  }
}
</script>

<style scoped>
.audio-model-config {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}

.audio-advanced {
  margin-top: 0.85rem;
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}

.param-install-hint {
  display: block;
  margin-top: 0.35rem;
  color: var(--text-color-secondary);
  line-height: 1.35;
}

.runtime-section__head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem 0.75rem;
}

.runtime-section + .runtime-section {
  margin-top: 1rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border-primary, #2a2f45);
}

.runtime-section .params-grid,
.runtime-empty-message {
  margin-top: 0.85rem;
}

.reference-path-field {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}

.reference-path-field__dropdown {
  width: 100%;
}
</style>
