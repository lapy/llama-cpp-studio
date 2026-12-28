<template>
  <article class="media-run" :aria-labelledby="headingId" data-testid="active-job-card">
    <header class="media-run__head">
      <div class="media-run__identity">
        <p class="media-run__eyebrow">
          <span>{{ kindLabel }}</span>
          <span aria-hidden="true">·</span>
          <span class="media-run__id">Job {{ shortId }}</span>
        </p>
        <h3 :id="headingId" class="media-run__title">{{ title }}</h3>
      </div>
      <Tag
        :value="stageText"
        :severity="pillSeverity"
        class="media-run__stage"
        data-testid="stage-pill"
      />
    </header>
    <p class="sr-only" role="status" aria-live="polite">{{ stageText }}</p>

    <div class="media-run__meta">
      <span v-if="elapsedLabel" class="media-run__stat" data-testid="elapsed">
        <i class="pi pi-clock" aria-hidden="true" />
        {{ elapsedLabel }}
      </span>
      <span v-if="gpuLabel" class="media-run__stat">
        <i class="pi pi-server" aria-hidden="true" />
        {{ gpuLabel }}
      </span>
      <span
        v-if="isActive && connectionLabel"
        class="media-run__connection"
        :class="`media-run__connection--${connectionState}`"
        role="status"
        aria-live="polite"
        data-testid="connection-state"
      >
        <i class="pi pi-wifi" aria-hidden="true" />
        {{ connectionLabel }}
      </span>
    </div>

    <div v-if="hasSteps || hasPercent" class="media-run__steps">
      <span class="media-run__steps-label">{{ progressText }}</span>
      <progress
        class="media-run__progress"
        :value="progressValue"
        :max="progressMax"
        :aria-label="`${stageText} progress`"
        data-testid="run-progress"
      >
        {{ progressText }}
      </progress>
    </div>

    <p v-if="job.status === 'queued' && isActive" class="page-form__hint" role="status">
      Waiting for a GPU lease. The runner starts this job as soon as its devices are free.
    </p>

    <StateBanner v-if="errorMessage && !isActive" severity="error" data-testid="run-error">
      {{ errorMessage }}
    </StateBanner>

    <StateBanner v-if="connectionFailed" severity="warning" data-testid="connection-error">
      {{ connectionError || 'Live updates disconnected.' }}
      <template #actions>
        <Button
          label="Retry live updates"
          icon="pi pi-refresh"
          size="small"
          type="button"
          @click="$emit('reconnect')"
        />
      </template>
    </StateBanner>

    <div v-if="showCancel" class="media-run__actions">
      <Button
        label="Cancel run"
        icon="pi pi-stop"
        size="small"
        severity="secondary"
        outlined
        type="button"
        :loading="cancelling"
        :disabled="cancelling"
        data-testid="cancel-run"
        @click="$emit('cancel')"
      />
    </div>

    <details class="media-run__logs" :open="logOpen" data-testid="run-logs" @toggle="onLogToggle">
      <summary class="media-run__logs-summary">
        <span>Run log</span>
        <span class="media-run__log-count"
          >{{ logs.length }} line{{ logs.length === 1 ? '' : 's' }}</span
        >
      </summary>
      <LogOutput
        :lines="logs"
        :live="isActive"
        :empty-message="emptyLogMessage"
        height="16rem"
        aria-label="Run log output"
      />
    </details>

    <section
      v-if="completed && artifactUrl"
      class="media-run__result"
      :aria-labelledby="resultHeadingId"
      data-testid="run-result"
    >
      <div class="media-run__result-head">
        <h4 :id="resultHeadingId" class="media-run__result-title">Result</h4>
        <a
          class="p-button p-button-sm p-button-outlined p-button-secondary media-run__download"
          :href="artifactUrl"
          :download="downloadName"
          :aria-label="`Download result (${downloadName})`"
          data-testid="run-result-download"
        >
          <i class="pi pi-download" aria-hidden="true" />
          <span>Download result</span>
        </a>
      </div>
      <div class="media-run__result-stage" data-testid="run-result-stage">
        <video
          v-if="resultKind === 'video'"
          class="media-run__result-media"
          :src="artifactUrl"
          controls
          playsinline
          preload="metadata"
          :aria-label="`${title} result video`"
          data-testid="run-result-video"
        ></video>
        <audio
          v-else-if="resultKind === 'audio'"
          class="media-run__result-media"
          :src="artifactUrl"
          controls
          preload="metadata"
          :aria-label="`${title} result audio`"
          data-testid="run-result-audio"
        ></audio>
        <img
          v-else
          class="media-run__result-media"
          :src="artifactUrl"
          :alt="`${title} result`"
          loading="eager"
          decoding="async"
          data-testid="run-result-image"
        />
      </div>
    </section>
  </article>
</template>

<script setup>
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import StateBanner from '@/components/common/StateBanner.vue'
import LogOutput from '@/components/common/LogOutput.vue'
import {
  artifactUrlForJob,
  downloadFilenameForJob,
  elapsedSecondsForJob,
  formatElapsedSeconds,
  gpuProfileLabelForJob,
  mediaKindForJob,
  mediaKindLabel,
  mediaStageLabel,
  mediaStatusLabel,
  mediaStatusSeverity,
} from './mediaFormat'

const props = defineProps({
  job: { type: Object, required: true },
  preset: { type: Object, default: null },
  progress: { type: Object, default: null },
  logs: { type: Array, default: () => [] },
  isActive: { type: Boolean, default: false },
  cancelling: { type: Boolean, default: false },
  connectionState: { type: String, default: 'idle' },
  connectionError: { type: String, default: '' },
})

defineEmits(['cancel', 'reconnect'])

const headingId = computed(() => `media-run-title-${props.job?.id || 'active'}`)
const shortId = computed(() => String(props.job?.id || '').slice(0, 8))
const kindLabel = computed(() => mediaKindLabel(props.preset, props.job))
const title = computed(
  () => String(props.preset?.label || '').trim() || kindLabel.value || 'Media job',
)
const gpuLabel = computed(() => gpuProfileLabelForJob(props.job, []))
const statusLabel = computed(() => mediaStatusLabel(props.job?.status))
const stageText = computed(() => {
  if (!props.isActive) return statusLabel.value
  return mediaStageLabel(props.preset, props.progress) || statusLabel.value
})
const pillSeverity = computed(() => mediaStatusSeverity(props.job?.status))
const errorMessage = computed(() => String(props.job?.error || '').trim())
const completed = computed(() => !props.isActive && props.job?.status === 'completed')
const showCancel = computed(() => props.isActive)
const artifactUrl = computed(() => artifactUrlForJob(props.job))
const downloadName = computed(() => downloadFilenameForJob(props.job, props.preset))
const resultKind = computed(() => mediaKindForJob(props.job, props.preset))
const resultHeadingId = computed(() => `media-run-result-${props.job?.id || 'active'}-title`)

const step = computed(() => {
  const value = Number(props.progress?.step)
  return props.progress?.step !== null &&
    props.progress?.step !== undefined &&
    Number.isFinite(value)
    ? value
    : null
})
const totalSteps = computed(() => {
  const value = Number(props.progress?.total_steps)
  return props.progress?.total_steps !== null &&
    props.progress?.total_steps !== undefined &&
    Number.isFinite(value) &&
    value > 0
    ? value
    : null
})
const percent = computed(() => {
  const value = Number(props.progress?.percent)
  return props.progress?.percent !== null &&
    props.progress?.percent !== undefined &&
    Number.isFinite(value)
    ? value
    : null
})
const hasSteps = computed(() => step.value !== null && totalSteps.value !== null)
const hasPercent = computed(() => !hasSteps.value && percent.value !== null)
const clampedStep = computed(() =>
  hasSteps.value ? Math.max(0, Math.min(step.value, totalSteps.value)) : 0,
)
const clampedPercent = computed(() =>
  hasPercent.value ? Math.max(0, Math.min(percent.value, 100)) : 0,
)
const progressValue = computed(() => (hasSteps.value ? clampedStep.value : clampedPercent.value))
const progressMax = computed(() => (hasSteps.value ? totalSteps.value : 100))
const progressText = computed(() => {
  if (hasSteps.value) return `Step ${clampedStep.value} of ${totalSteps.value}`
  if (hasPercent.value) return `${Math.round(clampedPercent.value)}%`
  return ''
})

const connectionLabel = computed(() => {
  if (props.connectionState === 'connected') return 'Live updates connected'
  if (props.connectionState === 'connecting') return 'Connecting to live updates…'
  if (props.connectionState === 'retrying') return 'Reconnecting live updates…'
  if (props.connectionState === 'failed') return 'Live updates disconnected'
  return ''
})
const connectionFailed = computed(() => props.connectionState === 'failed')
const emptyLogMessage = computed(() =>
  props.isActive ? 'Waiting for log output…' : 'No log output was captured for this run.',
)

// Elapsed timer ticks once per second only while the job is active.
const now = ref(Date.now())
let timer = null

function stopElapsedTimer() {
  if (timer !== null) {
    clearInterval(timer)
    timer = null
  }
}

function startElapsedTimer() {
  stopElapsedTimer()
  if (!props.isActive) return
  now.value = Date.now()
  timer = setInterval(() => {
    now.value = Date.now()
  }, 1000)
}

const elapsedSeconds = computed(() => elapsedSecondsForJob(props.job, now.value))
const elapsedLabel = computed(() =>
  elapsedSeconds.value === null ? '' : `Elapsed ${formatElapsedSeconds(elapsedSeconds.value)}`,
)

// Progress, status, and (once finished) the inline result are the primary
// reading order. The full run log stays one click away instead of expanding
// the card by default.
const logOpen = ref(false)
watch(
  () => props.job?.id,
  () => {
    logOpen.value = false
  },
)
function onLogToggle(event) {
  logOpen.value = Boolean(event?.currentTarget?.open)
}

onMounted(startElapsedTimer)
watch(() => props.isActive, startElapsedTimer)
onUnmounted(stopElapsedTimer)
</script>

<style scoped>
.media-run {
  display: flex;
  flex-direction: column;
  gap: 0.7rem;
  min-width: 0;
  padding: 0.85rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 72%, transparent);
}

.media-run__head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.5rem;
}

.media-run__identity {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  min-width: 0;
}

.media-run__eyebrow {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem;
  margin: 0;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  letter-spacing: 0.02em;
}

.media-run__id {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}

.media-run__title {
  margin: 0;
  color: var(--text-primary);
  font-size: var(--text-lg);
  font-weight: 650;
  line-height: 1.3;
  overflow-wrap: anywhere;
}

.media-run__stage {
  flex: 0 0 auto;
}

.media-run__meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.35rem 0.85rem;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-variant-numeric: tabular-nums;
}

.media-run__stat {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  white-space: nowrap;
}

.media-run__stat .pi,
.media-run__connection .pi {
  font-size: 0.72rem;
}

.media-run__connection {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
}

.media-run__connection--connected {
  color: var(--status-success);
}

.media-run__connection--retrying,
.media-run__connection--connecting {
  color: var(--status-warning);
}

.media-run__connection--failed {
  color: var(--status-error);
}

.media-run__steps {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
}

.media-run__steps-label {
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.media-run__progress {
  width: 100%;
  height: 0.55rem;
  accent-color: var(--accent-primary);
}

.media-run__actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}

.media-run__download {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  text-decoration: none;
}

.media-run__result {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  min-width: 0;
}

.media-run__result-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
}

.media-run__result-title {
  margin: 0;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 650;
}

.media-run__result-stage {
  display: flex;
  align-items: center;
  justify-content: center;
  min-width: 0;
  overflow: hidden;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: var(--bg-primary);
}

.media-run__result-media {
  display: block;
  width: 100%;
  max-height: 22rem;
  object-fit: contain;
  background: var(--bg-primary);
}

audio.media-run__result-media {
  padding: 0.65rem;
}

.media-run__logs {
  min-width: 0;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-primary) 55%, transparent);
}

.media-run__logs-summary {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  min-height: 2.5rem;
  padding: 0.45rem 0.7rem;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 600;
  cursor: pointer;
  user-select: none;
}

.media-run__logs-summary:focus-visible {
  outline: 2px solid var(--accent-primary);
  outline-offset: -2px;
  border-radius: var(--radius-md);
}

.media-run__log-count {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-weight: 400;
  font-variant-numeric: tabular-nums;
}

.media-run__logs :deep(.log-viewer) {
  border: 0;
  border-top: 1px solid var(--border-primary);
  border-radius: 0 0 var(--radius-md) var(--radius-md);
}

@media (max-width: 640px) {
  .media-run {
    padding: 0.65rem;
  }

  .media-run__actions .p-button,
  .media-run__download {
    flex: 1 1 auto;
    justify-content: center;
  }
}
</style>
