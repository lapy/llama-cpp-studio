<template>
  <div :class="rootClasses">
    <PageHeader :title="embedded ? 'Generate' : 'Media'" :description="headerDescription">
      <template #title>
        <component :is="embedded ? 'h2' : 'h1'" class="page-title">
          {{ embedded ? 'Generate' : 'Media' }}
        </component>
      </template>
      <template #meta>
        <Tag
          v-if="selectedPreset"
          :value="selectedPreset.kind_label || selectedPreset.kind"
          severity="secondary"
          data-testid="selected-kind-tag"
        />
        <Tag
          v-if="mediaStore.jobsTotal"
          :value="`${mediaStore.jobsTotal} completed`"
          severity="secondary"
        />
      </template>
      <template #actions>
        <Button
          label="Refresh presets"
          icon="pi pi-refresh"
          size="small"
          severity="secondary"
          outlined
          type="button"
          :loading="mediaStore.presetsLoading"
          :disabled="mediaStore.presetsLoading"
          data-testid="presets-refresh"
          @click="refreshPresets"
        />
      </template>
    </PageHeader>

    <LoadingState v-if="booting" message="Loading media presets…" />

    <EmptyState
      v-else-if="!mediaStore.presets.length && mediaStore.presetsError"
      icon="pi pi-exclamation-circle"
      role="alert"
      title="Could not load media presets"
      :description="mediaStore.presetsError"
    >
      <Button
        label="Retry presets"
        icon="pi pi-refresh"
        type="button"
        :loading="mediaStore.presetsLoading"
        data-testid="presets-retry"
        @click="refreshPresets"
      />
    </EmptyState>

    <EmptyState
      v-else-if="!mediaStore.presets.length"
      icon="pi pi-images"
      title="No media presets available"
      description="No installed engine declares one-shot media presets yet. Install or update an engine definition, then refresh."
    >
      <Button
        label="Refresh presets"
        icon="pi pi-refresh"
        type="button"
        :loading="mediaStore.presetsLoading"
        data-testid="presets-refresh-empty"
        @click="refreshPresets"
      />
    </EmptyState>

    <template v-else>
      <StateBanner v-if="mediaStore.presetsError" severity="error" data-testid="presets-error">
        {{ mediaStore.presetsError }} Previously loaded presets are still shown.
        <template #actions>
          <Button
            label="Retry presets"
            icon="pi pi-refresh"
            size="small"
            type="button"
            :loading="mediaStore.presetsLoading"
            @click="refreshPresets"
          />
        </template>
      </StateBanner>

      <div class="media-layout">
        <div
          ref="composerRef"
          class="media-column media-column--composer"
          data-testid="media-composer"
        >
          <SectionTabs
            v-if="kindTabs.length"
            :model-value="selectedKind"
            :items="kindTabs"
            id-prefix="media-kind"
            single-panel
            variant="pills"
            aria-label="Media kind"
            @update:model-value="selectKind"
          />

          <div
            :id="`media-kind-panel-${selectedKind}`"
            role="tabpanel"
            :aria-labelledby="`media-kind-tab-${selectedKind}`"
            tabindex="0"
            class="media-composer__panel"
          >
            <PageSection
              title="Compose"
              description="Pick a preset, describe the result, and tune any advanced options the manifest exposes."
            >
              <p
                v-if="composerNotice"
                class="media-composer__notice"
                role="status"
                aria-live="polite"
                data-testid="composer-notice"
              >
                {{ composerNotice }}
              </p>

              <StateBanner
                v-if="capabilityBanner"
                :severity="capabilityBanner.severity"
                data-testid="capability-banner"
              >
                <p class="media-capability__title">{{ capabilityBanner.title }}</p>
                <p class="media-capability__message">{{ capabilityBanner.message }}</p>
                <ul v-if="capabilityBanner.checks.length" class="media-capability__checks">
                  <li v-for="check in capabilityBanner.checks" :key="check.id || check.label">
                    <strong>{{ check.label || check.id }}</strong>
                    <span v-if="check.detail"> — {{ check.detail }}</span>
                    <span
                      v-if="check.status && check.status !== 'failed'"
                      class="media-capability__status"
                    >
                      ({{ check.status }})
                    </span>
                  </li>
                </ul>
                <template #actions>
                  <Button
                    label="Refresh capabilities"
                    icon="pi pi-refresh"
                    size="small"
                    type="button"
                    :loading="mediaStore.presetsLoading"
                    data-testid="capability-refresh"
                    @click="refreshPresets"
                  />
                </template>
              </StateBanner>

              <div class="page-form page-form--single media-composer__form">
                <div class="page-form__field">
                  <label class="page-form__label" for="media-preset">Preset</label>
                  <Select
                    input-id="media-preset"
                    :model-value="selectedPresetId"
                    :options="presetOptions"
                    option-label="label"
                    option-value="value"
                    placeholder="Choose a preset"
                    :disabled="!presetOptions.length || mediaStore.submitting"
                    :aria-describedby="selectedPresetHint ? 'media-preset-hint' : undefined"
                    class="media-preset-select"
                    @update:model-value="selectPresetById"
                  />
                  <p v-if="selectedPresetHint" id="media-preset-hint" class="page-form__hint">
                    {{ selectedPresetHint }}
                  </p>
                </div>

                <div class="page-form__field">
                  <label class="page-form__label" for="media-gpu-profile">GPU profile</label>
                  <div class="media-gpu-row">
                    <Select
                      input-id="media-gpu-profile"
                      :model-value="selectedGpuProfile"
                      :options="gpuProfileOptions"
                      option-label="label"
                      option-value="value"
                      placeholder="Choose a GPU profile"
                      :disabled="!gpuProfileOptions.length || mediaStore.submitting"
                      :invalid="Boolean(selectedPreset) && !gpuProfileValid"
                      :aria-describedby="gpuHelp"
                      :aria-invalid="
                        Boolean(selectedPreset) && !gpuProfileValid ? 'true' : undefined
                      "
                      class="media-gpu-select"
                      @update:model-value="selectGpuProfile"
                    />
                    <Tag
                      v-if="gpuBadge"
                      :value="gpuBadge.label"
                      :severity="gpuBadge.severity"
                      :title="gpuBadge.detail"
                      data-testid="gpu-eviction-badge"
                    />
                  </div>
                  <p
                    v-if="gpuBadge?.detail"
                    id="media-gpu-badge-detail"
                    class="page-form__hint"
                    data-testid="gpu-eviction-detail"
                  >
                    {{ gpuBadge.detail }}
                  </p>
                  <p
                    v-if="selectedPreset && !allowedProfiles.length"
                    id="media-gpu-profile-error"
                    class="page-form__error"
                    role="alert"
                  >
                    No GPU profile is available for this preset. Refresh presets or check the GPU
                    profiles offered by the engine.
                  </p>
                </div>

                <MediaReferenceImages
                  v-if="maxReferenceImages > 0"
                  :model-value="references"
                  :max="maxReferenceImages"
                  :uploading="mediaStore.uploading"
                  :disabled="mediaStore.submitting"
                  :error="referenceError"
                  @update:model-value="updateReferences"
                  @insert="insertPictureToken"
                  @files="uploadReferenceFiles"
                  @dismiss-error="referenceError = ''"
                />

                <div class="page-form__field">
                  <div class="media-prompt__head">
                    <label class="page-form__label" for="media-prompt">
                      {{ promptLabel }}
                      <span v-if="promptRequired" aria-hidden="true">*</span>
                    </label>
                    <span
                      id="media-prompt-count"
                      class="media-prompt__count"
                      :class="{ 'media-prompt__count--over': promptTooLong }"
                    >
                      {{ promptCountLabel }}
                    </span>
                  </div>
                  <textarea
                    id="media-prompt"
                    ref="promptInput"
                    v-model="prompt"
                    class="p-textarea media-prompt"
                    :class="{ 'media-prompt--invalid': Boolean(promptError) }"
                    rows="5"
                    :maxlength="promptMax || undefined"
                    :placeholder="promptPlaceholder"
                    :required="promptRequired"
                    :aria-invalid="promptError ? 'true' : undefined"
                    :aria-describedby="promptDescribedBy"
                    :disabled="mediaStore.submitting"
                    @blur="promptTouched = true"
                    @input="onPromptInput"
                  ></textarea>
                  <p v-if="promptHelp" id="media-prompt-help" class="page-form__hint">
                    {{ promptHelp }}
                  </p>
                  <p
                    v-if="promptError"
                    id="media-prompt-error"
                    class="page-form__error"
                    role="alert"
                  >
                    {{ promptError }}
                  </p>
                </div>

                <details
                  v-if="paramSpecs.length"
                  class="media-advanced"
                  :open="advancedOpen"
                  data-testid="advanced-settings"
                  @toggle="onAdvancedToggle"
                >
                  <summary class="media-advanced__summary">
                    <span>Advanced settings</span>
                    <span class="media-advanced__count"
                      >{{ paramSpecs.length }}
                      {{ paramSpecs.length === 1 ? 'option' : 'options' }}</span
                    >
                  </summary>
                  <div class="media-advanced__body">
                    <MediaParamField
                      v-for="spec in paramSpecs"
                      :key="spec.key"
                      :id="`media-param-${spec.key}`"
                      :spec="spec"
                      :model-value="paramValues[spec.key]"
                      :error="paramErrors[spec.key] || ''"
                      :disabled="mediaStore.submitting"
                      @update:model-value="setParamValue(spec.key, $event)"
                    />
                  </div>
                </details>

                <StateBanner
                  v-if="mediaStore.submitError"
                  severity="error"
                  data-testid="submit-error"
                >
                  {{ mediaStore.submitError }}
                  <template #actions>
                    <Button
                      label="Dismiss"
                      size="small"
                      text
                      type="button"
                      @click="mediaStore.clearSubmitError()"
                    />
                  </template>
                </StateBanner>

                <div class="page-form__actions media-composer__actions">
                  <p
                    v-if="submitBlockedHint"
                    class="page-form__hint media-composer__blocked"
                    role="status"
                    data-testid="submit-blocked-hint"
                  >
                    {{ submitBlockedHint }}
                  </p>
                  <Button
                    label="Start job"
                    icon="pi pi-play"
                    type="button"
                    :loading="mediaStore.submitting"
                    :disabled="!canSubmit"
                    data-testid="media-submit"
                    @click="submitJob"
                  />
                </div>
              </div>
            </PageSection>
          </div>
        </div>

        <div class="media-column media-column--runs">
          <PageSection
            title="Active run"
            description="Live progress, logs, and controls for the job in flight."
            data-testid="active-run"
          >
            <StateBanner
              v-if="mediaStore.activeLookupError"
              severity="error"
              data-testid="active-lookup-error"
            >
              {{ mediaStore.activeLookupError }}
              <template #actions>
                <Button
                  label="Retry active run"
                  icon="pi pi-refresh"
                  size="small"
                  type="button"
                  :loading="mediaStore.activeLookupLoading"
                  @click="retryActiveLookup"
                />
              </template>
            </StateBanner>
            <StateBanner v-if="mediaStore.cancelError" severity="error" data-testid="cancel-error">
              {{ mediaStore.cancelError }}
              <template #actions>
                <Button
                  label="Dismiss"
                  size="small"
                  text
                  type="button"
                  @click="mediaStore.clearCancelError()"
                />
              </template>
            </StateBanner>

            <LoadingState
              v-if="mediaStore.activeLookupLoading && !mediaStore.activeJob"
              inline
              small
              message="Checking for an active media job…"
            />
            <MediaJobCard
              v-else-if="mediaStore.activeJob"
              :job="mediaStore.activeJob"
              :preset="activePreset"
              :progress="mediaStore.progress"
              :logs="mediaStore.logs"
              :is-active="activeIsActive"
              :cancelling="mediaStore.cancelling"
              :connection-state="mediaStore.connectionState"
              :connection-error="mediaStore.connectionError"
              @cancel="cancelActiveRun"
              @reconnect="retryLiveUpdates"
            />
            <EmptyState
              v-else-if="!mediaStore.activeLookupError"
              icon="pi pi-play"
              heading-tag="h3"
              title="No active run"
              description="Start a job from the composer to follow its stage, progress, and live log here."
            />
          </PageSection>

          <MediaGallery
            v-if="showGallery"
            :jobs="mediaStore.jobs"
            :presets="mediaStore.presets"
            :gpu-profiles="mediaStore.gpuProfiles"
            :total="mediaStore.jobsTotal"
            :loading="galleryLoading"
            :loading-more="mediaStore.jobsLoadingMore"
            :error="mediaStore.jobsError"
            :deleting-job-id="mediaStore.deletingJobId"
            :action-error="mediaStore.deleteError"
            @refresh="mediaStore.loadCompletedJobs()"
            @load-more="mediaStore.loadMoreJobs()"
            @reuse="reuseJob"
            @delete="confirmDeleteJob"
            @dismiss-error="mediaStore.clearDeleteError()"
          />
        </div>
      </div>
    </template>
  </div>
</template>

<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import axios from 'axios'
import { useConfirm } from 'primevue/useconfirm'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Select from 'primevue/select'
import Tag from 'primevue/tag'
import EmptyState from '@/components/common/EmptyState.vue'
import LoadingState from '@/components/common/LoadingState.vue'
import PageHeader from '@/components/common/PageHeader.vue'
import PageSection from '@/components/common/PageSection.vue'
import SectionTabs from '@/components/common/SectionTabs.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import MediaGallery from '@/components/media/MediaGallery.vue'
import MediaJobCard from '@/components/media/MediaJobCard.vue'
import MediaParamField from '@/components/media/MediaParamField.vue'
import MediaReferenceImages from '@/components/media/MediaReferenceImages.vue'
import {
  allowedGpuProfilesForPreset,
  gpuProfileBadge,
  isActiveMediaStatus,
  refAssetIdsForJob,
} from '@/components/media/mediaFormat'
import {
  buildMediaJobParams,
  collectParamErrors,
  normalizeMediaParamSpecs,
  referenceAssetIds,
  resolvePresetParamValues,
  resolvePromptSpec,
  resolveReferenceLimit,
  resolveReusedParamValues,
} from '@/components/media/mediaParams'
import { confirmDeleteMediaJob } from '@/components/media/mediaGalleryActions'
import { mediaAssetUrl } from '@/api/media'
import { mediaErrorMessage, useMediaStore } from '@/stores/media'

const props = defineProps({
  /** Render inside the Media hub: section heading, no page shell. */
  embedded: { type: Boolean, default: false },
  /** Inline visual gallery; the hub's Gallery tab passes false. */
  showGallery: { type: Boolean, default: true },
  /** Completed job handed off from the unified gallery for hydration. */
  pendingReuse: { type: Object, default: null },
})

const emit = defineEmits(['reuse-consumed'])

const mediaStore = useMediaStore()
const route = useRoute() || { query: {} }
const router = useRouter() || { replace: () => {} }
const toast = useToast()
const confirm = useConfirm()
const taskModelDefaults = ref(null)

const rootClasses = computed(() => [
  'media-workspace',
  props.embedded ? 'media-workspace--embedded' : 'page-shell page-shell--relaxed',
])
const headerDescription = computed(() =>
  props.embedded
    ? 'Compose a job from the manifest-driven presets and follow its live run. Completed outputs are saved in Gallery.'
    : 'Generate images and video with one-shot GPU jobs. Presets, options, and output types come from the installed engines.',
)

const selectedKind = ref('')
const selectedPresetId = ref('')
const selectedGpuProfile = ref('')
const prompt = ref('')
const promptTouched = ref(false)
const advancedOpen = ref(false)
const paramValues = ref({})
const references = ref([])
const referenceError = ref('')
const composerNotice = ref('')
const promptInput = ref(null)
const composerRef = ref(null)
let disposed = false

const SUPPORTED_IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp']
const SUPPORTED_IMAGE_NAME = /\.(png|jpe?g|webp)$/i

const booting = computed(() => !mediaStore.presetsLoaded && !mediaStore.presetsError)

const kindTabs = computed(() => {
  const tabs = []
  const seen = new Set()
  for (const preset of mediaStore.presets) {
    const kind = String(preset?.kind ?? '').trim()
    if (!kind || seen.has(kind)) continue
    seen.add(kind)
    tabs.push({ id: kind, label: String(preset.kind_label || kind) })
  }
  return tabs
})

const selectedPreset = computed(
  () => mediaStore.presets.find((preset) => preset.id === selectedPresetId.value) || null,
)

const presetOptions = computed(() => {
  const presets = mediaStore.presets
  const matching = selectedKind.value
    ? presets.filter((preset) => preset.kind === selectedKind.value)
    : presets
  const list = matching.length ? matching : presets
  return list.map((preset) => ({ value: preset.id, label: preset.label }))
})

const selectedPresetHint = computed(() => {
  const preset = selectedPreset.value
  if (!preset) return ''
  const parts = []
  if (preset.description) parts.push(String(preset.description).trim())
  if (preset.engine_label) parts.push(`Runs on ${preset.engine_label}.`)
  return parts.join(' ')
})

const allowedProfiles = computed(() =>
  allowedGpuProfilesForPreset(selectedPreset.value, mediaStore.gpuProfiles),
)

const gpuProfileOptions = computed(() =>
  allowedProfiles.value.map((profile) => ({ value: profile.id, label: profile.label })),
)

const gpuProfileValid = computed(
  () =>
    Boolean(selectedGpuProfile.value) &&
    allowedProfiles.value.some((profile) => profile.id === selectedGpuProfile.value),
)

const selectedProfile = computed(
  () =>
    allowedProfiles.value.find((profile) => profile.id === selectedGpuProfile.value) ||
    mediaStore.gpuProfiles.find((profile) => profile.id === selectedGpuProfile.value) ||
    null,
)

const gpuBadge = computed(() => gpuProfileBadge(selectedProfile.value))

const gpuHelp = computed(() => {
  const ids = []
  if (gpuBadge.value?.detail) ids.push('media-gpu-badge-detail')
  if (selectedPreset.value && !allowedProfiles.value.length) {
    ids.push('media-gpu-profile-error')
  }
  return ids.length ? ids.join(' ') : undefined
})

const selectedCapability = computed(() => {
  const preset = selectedPreset.value
  if (!preset) return null
  return (
    mediaStore.capabilities.find(
      (capability) => String(capability?.engine_id) === String(preset.engine_id),
    ) || null
  )
})

const nonOkChecks = computed(() => {
  const checks = Array.isArray(selectedCapability.value?.checks)
    ? selectedCapability.value.checks
    : []
  return checks.filter(
    (check) => check && check.status && String(check.status).toLowerCase() !== 'ok',
  )
})

const capabilityReady = computed(() => {
  const capability = selectedCapability.value
  if (!selectedPreset.value || !capability) return false
  if (capability.ready !== true) return false
  return !nonOkChecks.value.some((check) => String(check.status).toLowerCase() === 'failed')
})

const capabilityBanner = computed(() => {
  if (!selectedPreset.value || capabilityReady.value) return null
  const preset = selectedPreset.value
  const capability = selectedCapability.value
  const engineLabel = capability?.engine_label || preset.engine_label || 'This media engine'
  if (!capability) {
    return {
      severity: 'warning',
      title: 'Media capability unavailable',
      message: `No readiness report is available for ${engineLabel}. Refresh capabilities to check the installation.`,
      checks: [],
    }
  }
  if (nonOkChecks.value.length) {
    return {
      severity: 'error',
      title: `${engineLabel} is not ready`,
      message: 'Resolve the failed checks, then refresh capabilities before starting a job.',
      checks: nonOkChecks.value,
    }
  }
  return {
    severity: 'warning',
    title: `${engineLabel} is not ready`,
    message:
      'The capability probe has not marked this engine ready. Refresh capabilities to re-check the installation.',
    checks: [],
  }
})

const paramSpecs = computed(() => normalizeMediaParamSpecs(selectedPreset.value?.params))
const paramErrors = computed(() => collectParamErrors(paramSpecs.value, paramValues.value))
const invalidParamCount = computed(() => Object.keys(paramErrors.value).length)

const promptSpec = computed(() => resolvePromptSpec(selectedPreset.value))
const promptLabel = computed(() => promptSpec.value.label)
const promptRequired = computed(() => promptSpec.value.required)
const promptMax = computed(() => promptSpec.value.maxLength)
const promptPlaceholder = computed(() => promptSpec.value.placeholder)
const promptTooLong = computed(
  () => promptMax.value !== null && prompt.value.length > promptMax.value,
)
const promptMissing = computed(() => promptRequired.value && prompt.value.trim() === '')
const promptError = computed(() => {
  if (promptTooLong.value) {
    return `${promptLabel.value} must be ${promptMax.value} characters or fewer.`
  }
  if (promptMissing.value && promptTouched.value) {
    return 'Enter a prompt before starting a job.'
  }
  return ''
})
const promptCountLabel = computed(() =>
  promptMax.value !== null
    ? `${prompt.value.length} / ${promptMax.value}`
    : `${prompt.value.length} characters`,
)
const promptValid = computed(() => !promptTooLong.value && !promptMissing.value)

const maxReferenceImages = computed(() => {
  const base = resolveReferenceLimit(selectedPreset.value)
  const handoff = taskModelDefaults.value
  if (
    handoff &&
    handoff.presetId === selectedPreset.value?.id &&
    Number.isInteger(handoff.referenceLimit)
  ) {
    return Math.min(base, handoff.referenceLimit)
  }
  return base
})
const promptHelp = computed(() =>
  maxReferenceImages.value > 0 ? 'Use <Picture N> to point the prompt at a reference image.' : '',
)
const promptDescribedBy = computed(() => {
  const ids = []
  if (promptHelp.value) ids.push('media-prompt-help')
  ids.push('media-prompt-count')
  if (promptError.value) ids.push('media-prompt-error')
  return ids.join(' ')
})

const canSubmit = computed(
  () =>
    Boolean(selectedPreset.value) &&
    capabilityReady.value &&
    gpuProfileValid.value &&
    !mediaStore.submitting &&
    !mediaStore.uploading &&
    promptValid.value &&
    invalidParamCount.value === 0,
)

const submitBlockedHint = computed(() => {
  if (!selectedPreset.value) return ''
  if (!capabilityReady.value) return 'Resolve the capability check above to start a job.'
  if (!gpuProfileValid.value) return 'Choose an available GPU profile to start a job.'
  if (mediaStore.uploading) return 'Wait for the reference images to finish uploading.'
  if (promptTooLong.value) return promptError.value
  if (promptMissing.value) return 'Enter a prompt to start a job.'
  if (invalidParamCount.value) {
    const count = invalidParamCount.value
    return `Fix ${count} advanced ${count === 1 ? 'setting' : 'settings'} before starting a job.`
  }
  return ''
})

const activePreset = computed(
  () => mediaStore.presets.find((preset) => preset.id === mediaStore.activeJob?.preset_id) || null,
)
const activeIsActive = computed(() => isActiveMediaStatus(mediaStore.activeJob?.status))
const galleryLoading = computed(
  () => mediaStore.jobsLoading || (!mediaStore.jobsLoaded && !mediaStore.jobsError),
)

watch(invalidParamCount, (count) => {
  if (count > 0) advancedOpen.value = true
})

function ensureParamValues(preset) {
  const specs = normalizeMediaParamSpecs(preset?.params)
  const defaults = resolvePresetParamValues(preset)
  const next = {}
  for (const spec of specs) {
    next[spec.key] = Object.prototype.hasOwnProperty.call(paramValues.value, spec.key)
      ? paramValues.value[spec.key]
      : defaults[spec.key]
  }
  paramValues.value = next
}

function referenceLimitForPreset(preset) {
  if (preset?.id && preset.id === selectedPreset.value?.id) return maxReferenceImages.value
  return resolveReferenceLimit(preset)
}

function applyPresetDefaults(preset) {
  if (!preset) return
  paramValues.value = resolvePresetParamValues(preset)
  const handoff = taskModelDefaults.value
  if (handoff && handoff.presetId === preset.id) {
    for (const spec of normalizeMediaParamSpecs(preset.params)) {
      if (Object.prototype.hasOwnProperty.call(handoff.defaults || {}, spec.key)) {
        paramValues.value[spec.key] = handoff.defaults[spec.key]
      }
    }
  }
  const allowed = allowedGpuProfilesForPreset(preset, mediaStore.gpuProfiles)
  selectedGpuProfile.value =
    allowed.find((profile) => profile.id === handoff?.gpuProfile)?.id || allowed[0]?.id || ''
  const max = referenceLimitForPreset(preset)
  if (max <= 0) references.value = []
  else if (references.value.length > max) references.value = references.value.slice(0, max)
  referenceError.value = ''
}

function reconcileSelection() {
  const presets = mediaStore.presets
  if (!presets.length) {
    selectedKind.value = ''
    selectedPresetId.value = ''
    selectedGpuProfile.value = ''
    paramValues.value = {}
    return
  }
  const tabIds = kindTabs.value.map((tab) => tab.id)
  let preset = presets.find((item) => item.id === selectedPresetId.value) || null
  if (!preset) {
    const kind = tabIds.includes(selectedKind.value) ? selectedKind.value : tabIds[0] || ''
    selectedKind.value = kind
    preset = presets.find((item) => item.kind === kind) || presets[0]
    selectedPresetId.value = preset?.id || ''
    if (preset?.kind) selectedKind.value = preset.kind
    applyPresetDefaults(preset)
    return
  }
  selectedPresetId.value = preset.id
  if (preset.kind && tabIds.includes(preset.kind)) selectedKind.value = preset.kind
  else if (!tabIds.includes(selectedKind.value)) {
    selectedKind.value = tabIds[0] || preset.kind || ''
  }
  ensureParamValues(preset)
  const allowed = allowedGpuProfilesForPreset(preset, mediaStore.gpuProfiles)
  if (!allowed.some((profile) => profile.id === selectedGpuProfile.value)) {
    selectedGpuProfile.value = allowed[0]?.id || ''
  }
  const max = referenceLimitForPreset(preset)
  if (max <= 0) references.value = []
  else if (references.value.length > max) references.value = references.value.slice(0, max)
}

function selectKind(kind) {
  if (kind === selectedKind.value) return
  const preset = mediaStore.presets.find((item) => item.kind === kind)
  if (!preset) return
  selectedKind.value = kind
  selectedPresetId.value = preset.id
  composerNotice.value = ''
  mediaStore.clearSubmitError()
  applyPresetDefaults(preset)
}

function selectPresetById(id) {
  if (!id || id === selectedPresetId.value) return
  const preset = mediaStore.presets.find((item) => item.id === id)
  if (!preset) return
  selectedPresetId.value = preset.id
  if (preset.kind) selectedKind.value = preset.kind
  composerNotice.value = ''
  mediaStore.clearSubmitError()
  applyPresetDefaults(preset)
}

function selectGpuProfile(id) {
  if (!id) return
  selectedGpuProfile.value = id
}

function requestedPresetId() {
  const raw = route.query?.preset
  return Array.isArray(raw) ? String(raw[0] ?? '') : String(raw ?? '')
}

function applyRequestedPreset() {
  const requested = requestedPresetId()
  if (!requested) return false
  const preset = mediaStore.presets.find((item) => item.id === requested)
  if (!preset) return false
  if (selectedPresetId.value !== preset.id) selectPresetById(preset.id)
  else if (preset.kind) selectedKind.value = preset.kind
  return true
}

function clearHandoffQuery() {
  if (!route.query?.preset && !route.query?.model) return
  const query = { ...(route.query || {}) }
  delete query.preset
  delete query.model
  router.replace({ query })
}

async function loadTaskModelDefaults() {
  const raw = route.query?.model
  const modelId = Array.isArray(raw) ? String(raw[0] ?? '') : String(raw ?? '')
  if (!modelId) return
  try {
    const { data } = await axios.get(`/api/models/${encodeURIComponent(modelId)}/config`)
    const presets = data?.media_task_presets || {}
    const kind = Object.keys(presets)[0] || ''
    if (!kind) return
    taskModelDefaults.value = {
      modelId,
      presetId: String(presets[kind] || ''),
      defaults: data?.media_task_defaults || {},
      gpuProfile: String(data?.media_task_gpu_profiles?.[kind] || ''),
      referenceLimit: data?.media_task_reference_limit,
    }
  } catch {
    taskModelDefaults.value = null
  }
}

function setParamValue(key, value) {
  paramValues.value = { ...paramValues.value, [key]: value }
}

function updateReferences(next) {
  references.value = Array.isArray(next) ? next : []
  referenceError.value = ''
}

function onAdvancedToggle(event) {
  advancedOpen.value = Boolean(event?.currentTarget?.open)
}

function onPromptInput() {
  if (prompt.value) promptTouched.value = true
}

async function refreshPresets() {
  const loaded = await mediaStore.loadPresets({ refresh: true })
  if (loaded) reconcileSelection()
}

async function retryActiveLookup() {
  await mediaStore.restoreActiveJob()
}

function isSupportedImageFile(file) {
  const type = String(file?.type || '').toLowerCase()
  if (SUPPORTED_IMAGE_TYPES.includes(type)) return true
  return SUPPORTED_IMAGE_NAME.test(String(file?.name || ''))
}

async function uploadReferenceFiles(files) {
  referenceError.value = ''
  const list = Array.from(files || [])
  if (!list.length) return
  const max = maxReferenceImages.value
  const remaining = max - references.value.length
  if (remaining <= 0) {
    referenceError.value = `This preset allows at most ${max} reference image${max === 1 ? '' : 's'}.`
    return
  }
  const accepted = list.filter(isSupportedImageFile)
  if (!accepted.length) {
    referenceError.value = 'Choose PNG, JPEG, or WebP images.'
    return
  }
  if (accepted.length < list.length) {
    referenceError.value = 'Some files were skipped. Choose PNG, JPEG, or WebP images.'
  }
  const toUpload = accepted.slice(0, remaining)
  if (accepted.length > remaining) {
    referenceError.value = `Only ${remaining} of ${accepted.length} selected images can be added; this preset allows ${max}.`
  }
  for (const file of toUpload) {
    try {
      const asset = await mediaStore.uploadAsset(file)
      if (disposed) return
      if (references.value.length >= maxReferenceImages.value) break
      references.value = references.value.concat([
        {
          asset_id: asset.asset_id,
          url: asset.url || mediaAssetUrl(asset.asset_id),
          filename: asset.filename || file.name || '',
        },
      ])
    } catch (error) {
      if (disposed) return
      referenceError.value = mediaErrorMessage(
        error,
        `Could not upload ${file.name || 'that image'}. Try again.`,
      )
    }
  }
}

async function insertPictureToken(index) {
  const reference = references.value[index]
  if (!reference) return
  const token = `<Picture ${index + 1}>`
  const field = promptInput.value
  const current = prompt.value ?? ''
  const start =
    field && typeof field.selectionStart === 'number' ? field.selectionStart : current.length
  const end = field && typeof field.selectionEnd === 'number' ? field.selectionEnd : start
  const safeStart = Math.max(0, Math.min(start, current.length))
  const safeEnd = Math.max(safeStart, Math.min(end, current.length))
  prompt.value = current.slice(0, safeStart) + token + current.slice(safeEnd)
  if (prompt.value.trim()) promptTouched.value = true
  await nextTick()
  if (disposed) return
  const input = promptInput.value
  if (input) {
    input.focus({ preventScroll: true })
    try {
      input.setSelectionRange(safeStart + token.length, safeStart + token.length)
    } catch {
      // Non-text controls do not support selection ranges.
    }
  }
}

function buildCreatePayload() {
  return {
    preset_id: selectedPreset.value.id,
    gpu_profile: selectedGpuProfile.value,
    prompt: prompt.value,
    ref_asset_ids: referenceAssetIds(references.value),
    params: buildMediaJobParams(paramSpecs.value, paramValues.value),
  }
}

async function submitJob() {
  if (!canSubmit.value) return
  composerNotice.value = ''
  referenceError.value = ''
  const job = await mediaStore.submitJob(buildCreatePayload())
  if (!job) return
  toast.add({
    severity: 'success',
    summary: 'Media job submitted',
    detail: 'Live progress appears under Active run.',
    life: 3000,
  })
  // The lease manager changes eviction/leased state as soon as the job is
  // accepted; refresh presets so the live badge stays accurate.
  if (await mediaStore.loadPresets()) reconcileSelection()
}

async function cancelActiveRun() {
  if (!mediaStore.activeJob || mediaStore.cancelling) return
  const result = await mediaStore.cancelActiveJob()
  if (!result) {
    if (mediaStore.cancelError) {
      toast.add({
        severity: 'error',
        summary: 'Cancel failed',
        detail: mediaStore.cancelError,
        life: 5000,
      })
    }
    return
  }
  if (isActiveMediaStatus(result.status)) {
    toast.add({
      severity: 'info',
      summary: 'Cancellation requested',
      detail: 'The runner will stop the job and release its GPUs.',
      life: 3000,
    })
  }
}

async function retryLiveUpdates() {
  await mediaStore.retryLiveUpdates()
}

function prefersReducedMotion() {
  try {
    return (
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    )
  } catch {
    return false
  }
}

function scrollComposerIntoView() {
  const element = composerRef.value
  if (element && typeof element.scrollIntoView === 'function') {
    element.scrollIntoView({
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      block: 'start',
    })
  }
}

function reuseJob(job) {
  if (!job) return
  const preset = mediaStore.presets.find((item) => item.id === job.preset_id)
  if (!preset) {
    toast.add({
      severity: 'error',
      summary: 'Preset unavailable',
      detail: 'This job used a preset that is no longer offered. Refresh presets and try again.',
      life: 5000,
    })
    return
  }
  const params = job.params && typeof job.params === 'object' ? job.params : {}
  const promptValue = typeof params.prompt === 'string' ? params.prompt : ''
  const refIds = refAssetIdsForJob(job)
  const allowed = allowedGpuProfilesForPreset(preset, mediaStore.gpuProfiles)
  const hydrated = resolveReusedParamValues(preset, params)
  const defaults = resolvePresetParamValues(preset)
  const differs = Object.keys(hydrated).some(
    (key) => String(hydrated[key]) !== String(defaults[key]),
  )

  selectedKind.value = preset.kind || selectedKind.value
  selectedPresetId.value = preset.id
  selectedGpuProfile.value = allowed.some((profile) => profile.id === job.gpu_profile)
    ? job.gpu_profile
    : allowed[0]?.id || ''
  prompt.value = promptValue
  promptTouched.value = false
  paramValues.value = hydrated
  references.value = refIds.map((assetId) => ({
    asset_id: assetId,
    url: mediaAssetUrl(assetId),
    filename: '',
  }))
  referenceError.value = ''
  mediaStore.clearSubmitError()
  composerNotice.value = `Loaded ${preset.label || 'preset'} settings from completed job ${String(job.id).slice(0, 8)}.`
  if (differs) advancedOpen.value = true

  nextTick(() => {
    if (disposed) return
    scrollComposerIntoView()
    promptInput.value?.focus({ preventScroll: true })
  })
}

let consumedReuseJob = null

/**
 * Hydrate a pending handoff from the unified Gallery once presets are known.
 * `reuseJob` remains the single hydration path for inline and cross-tab reuse.
 */
function consumePendingReuse() {
  if (disposed || !props.pendingReuse || !mediaStore.presetsLoaded) return
  if (props.pendingReuse === consumedReuseJob) return
  consumedReuseJob = props.pendingReuse
  reuseJob(props.pendingReuse)
  emit('reuse-consumed', props.pendingReuse)
}

watch(
  () => props.pendingReuse,
  (job) => {
    if (!job) {
      consumedReuseJob = null
      return
    }
    consumePendingReuse()
  },
)
watch(() => [mediaStore.presetsLoaded, mediaStore.presets], consumePendingReuse)

function confirmDeleteJob(job) {
  confirmDeleteMediaJob(job, { confirm, toast, mediaStore })
}

watch(
  () => mediaStore.finishedJob,
  (job) => {
    if (!job) return
    if (job.status === 'completed') {
      toast.add({
        severity: 'success',
        summary: 'Media job completed',
        detail: 'The artifact is now in Gallery.',
        life: 4000,
      })
    } else if (job.status === 'failed') {
      toast.add({
        severity: 'error',
        summary: 'Media job failed',
        detail: job.error || 'The runner did not produce an artifact.',
        life: 6000,
      })
    } else if (job.status === 'cancelled') {
      toast.add({
        severity: 'info',
        summary: 'Media job cancelled',
        detail: 'The job stopped and its GPUs were released.',
        life: 4000,
      })
    }
  },
)

onMounted(async () => {
  const presetsRequest = mediaStore.loadPresets()
  const taskModelRequest = loadTaskModelDefaults()
  mediaStore.loadCompletedJobs()
  mediaStore.restoreActiveJob()
  await Promise.all([presetsRequest, taskModelRequest])
  if (!disposed) {
    reconcileSelection()
    if (applyRequestedPreset()) clearHandoffQuery()
    consumePendingReuse()
  }
})

watch(
  () => route.query.preset,
  () => {
    if (!disposed && applyRequestedPreset()) clearHandoffQuery()
  },
)

onUnmounted(() => {
  disposed = true
  mediaStore.closeEvents()
})
</script>

<style scoped>
.media-workspace--embedded {
  display: flex;
  flex-direction: column;
  gap: var(--spacing-lg, 1rem);
  min-width: 0;
}

.media-workspace--embedded :deep(.page-header .page-title) {
  font-size: var(--text-xl);
}

.media-layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 1rem;
  align-items: start;
}

.media-column {
  display: flex;
  flex-direction: column;
  gap: 1rem;
  min-width: 0;
}

.media-column--composer {
  scroll-margin-top: 1rem;
}

.media-composer__panel:focus-visible {
  border-radius: var(--radius-lg);
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
}

.media-composer__notice {
  margin: 0;
  padding: 0.55rem 0.7rem;
  border: 1px solid color-mix(in srgb, var(--accent-primary) 32%, transparent);
  border-radius: var(--radius-md);
  background: var(--status-info-soft);
  color: var(--text-primary);
  font-size: var(--text-sm);
}

.media-capability__title {
  margin: 0 0 0.2rem;
  font-weight: 600;
}

.media-capability__message {
  margin: 0;
}

.media-capability__checks {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  margin: 0.4rem 0 0;
  padding-left: 1.1rem;
  font-size: var(--text-xs);
}

.media-capability__status {
  color: var(--text-secondary);
}

.media-composer__form {
  gap: 0.9rem;
}

.media-preset-select,
.media-gpu-select {
  width: 100%;
}

.media-gpu-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}

.media-gpu-row .media-gpu-select {
  flex: 1 1 12rem;
  width: auto;
  min-width: 0;
}

.media-prompt__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.35rem 0.75rem;
}

.media-prompt__count {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.media-prompt__count--over {
  color: var(--status-error);
  font-weight: 600;
}

.media-prompt {
  width: 100%;
  min-height: 7rem;
  resize: vertical;
}

.media-prompt--invalid {
  border-color: var(--status-error);
}

.media-advanced {
  min-width: 0;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 70%, transparent);
}

.media-advanced__summary {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.45rem;
  min-height: 2.75rem;
  padding: 0.55rem 0.75rem;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 600;
  cursor: pointer;
}

.media-advanced__summary:focus-visible {
  border-radius: var(--radius-md);
  outline: 2px solid var(--accent-primary);
  outline-offset: -2px;
}

.media-advanced__count {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-weight: 400;
}

.media-advanced__body {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 13.5rem), 1fr));
  gap: 0.85rem;
  padding: 0.75rem;
  border-top: 1px solid var(--border-primary);
}

.media-composer__actions {
  align-items: center;
  justify-content: space-between;
}

.media-composer__blocked {
  flex: 1 1 16rem;
  margin: 0;
}

@media (min-width: 1040px) {
  .media-layout {
    grid-template-columns: minmax(0, 1.02fr) minmax(0, 0.98fr);
    gap: 1.1rem;
  }
}

@media (max-width: 640px) {
  .media-advanced__body {
    grid-template-columns: minmax(0, 1fr);
    padding: 0.65rem;
  }

  .media-composer__actions {
    justify-content: stretch;
  }

  .media-composer__actions .p-button {
    flex: 1 1 auto;
  }
}

@media (prefers-reduced-motion: reduce) {
  .media-workspace {
    scroll-behavior: auto;
  }
}
</style>
