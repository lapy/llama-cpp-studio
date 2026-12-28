<template>
  <div class="model-actions" :class="{ 'model-actions--compact': compact }">
    <!-- Status stays on its own line so the primary keeps its full, unclipped width. -->
    <div v-if="needsSetup" class="model-actions__status">
      <Tag
        class="model-actions__setup-tag"
        value="Needs setup"
        severity="warn"
        :title="setupHint"
        v-tooltip.top="setupHint"
      />
    </div>

    <Button
      ref="primaryRef"
      :class="[
        'model-actions__primary',
        { 'model-actions__primary--connect': primary.action === 'connect' },
      ]"
      :label="primary.label"
      :icon="primary.icon"
      :severity="primary.severity"
      :size="compact ? 'small' : undefined"
      :loading="primary.loading"
      :disabled="primary.disabled"
      :aria-busy="primary.busy ? 'true' : undefined"
      :aria-label="primary.ariaLabel"
      :aria-describedby="primary.describedby"
      v-tooltip.top="primary.tooltip"
      @click="onPrimary"
    />

    <!-- One equal-width row: two or three cells, never a ragged wrap. -->
    <div class="model-actions__secondary">
      <Button
        v-if="showStop"
        ref="stopRef"
        class="model-actions__chip model-actions__stop model-actions__chip--stop"
        :label="compact ? undefined : 'Stop'"
        icon="pi pi-stop-circle"
        size="small"
        :aria-label="stopLabel"
        v-tooltip.top="stopTooltip"
        @click="activate('stop', $event)"
      />

      <Button
        v-if="isAudio && runtimeState.key !== 'running'"
        class="model-actions__chip model-actions__chip--audio"
        :label="compact ? undefined : 'Open Audio'"
        icon="pi pi-volume-up"
        size="small"
        :aria-label="`Open audio for ${label}`"
        v-tooltip.top="'Open audio'"
        @click="activate('audio', $event)"
      />

      <Button
        v-if="!needsSetup && !isTaskModel"
        class="model-actions__chip model-actions__chip--configure"
        :label="compact ? undefined : 'Configure'"
        icon="pi pi-cog"
        size="small"
        :aria-label="`Configure ${label}`"
        v-tooltip.top="'Configure'"
        @click="activate('configure', $event)"
      />

      <details class="model-actions__menu" @click.stop>
        <summary
          class="model-actions__chip model-actions__chip--more"
          :aria-label="`More actions for ${label}`"
        >
          <i class="pi pi-ellipsis-v" aria-hidden="true" />
          <span v-if="!compact" class="model-actions__more-label">More</span>
        </summary>
        <div class="model-actions__menu-panel">
          <button
            v-if="primary.action === 'connect'"
            type="button"
            class="model-actions__connect-menu"
            :aria-label="`Connect ${label}`"
            @click="activate('connect', $event)"
          >
            <i class="pi pi-link" aria-hidden="true" />
            Connect
          </button>
          <button
            v-if="needsSetup && !isTaskModel"
            type="button"
            class="model-actions__start-defaults"
            :aria-label="`Start ${label} with defaults`"
            title="Start without reviewing settings. The engine and context defaults are used."
            @click="activate('start', $event)"
          >
            <i class="pi pi-play" aria-hidden="true" />
            Start with defaults
          </button>
          <ModelWarmupButton
            v-if="!isTaskModel"
            :model="model"
            :disabled="runtimeState.key === 'starting' || runtimeState.key === 'stopping'"
          />
          <button type="button" class="model-actions__delete" @click="activate('delete', $event)">
            <i class="pi pi-trash" aria-hidden="true" />
            Delete
          </button>
        </div>
      </details>
    </div>

    <p
      v-if="errorId && errorText"
      :id="errorId"
      class="model-actions__error"
      :title="errorText"
      role="alert"
    >
      {{ errorText }}
    </p>
  </div>
</template>

<script setup>
import { computed, nextTick, ref, useId, watch } from 'vue'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import { modelNeedsSetup, modelRuntimeState } from '@/utils/modelPresentation'
import { isAudioPackage } from '@/utils/audioModel'
import ModelWarmupButton from '@/components/ModelWarmupButton.vue'

const props = defineProps({
  model: {
    type: Object,
    required: true,
  },
  /** Display name for accessible labels; falls back to the quantization name. */
  name: {
    type: String,
    default: '',
  },
  isStarting: {
    type: Boolean,
    default: false,
  },
  isStopping: {
    type: Boolean,
    default: false,
  },
  /** Icon-only secondary actions, used by the compact list layout. */
  compact: {
    type: Boolean,
    default: false,
  },
  /** Use inside clickable rows/headers so clicks do not bubble. */
  stopPropagation: {
    type: Boolean,
    default: false,
  },
})

const emit = defineEmits(['start', 'stop', 'configure', 'connect', 'audio', 'delete', 'refresh'])

const primaryRef = ref(null)
const stopRef = ref(null)
const generatedId = useId()
const errorId = computed(() =>
  props.model?.last_error ? `model-error-${generatedId.replace(/[^a-zA-Z0-9_-]/g, '-')}` : '',
)
const label = computed(
  () =>
    props.name || props.model?.quantization || props.model?.name || String(props.model?.id || ''),
)
const runtimeState = computed(() =>
  modelRuntimeState(props.model, {
    isStarting: props.isStarting,
    isStopping: props.isStopping,
  }),
)
const isAudio = computed(() => isAudioPackage(props.model))
const isTaskModel = computed(() => Boolean(props.model?.task_generation?.managed))
const needsSetup = computed(() => modelNeedsSetup(props.model, runtimeState.value))
const setupHint = computed(
  () =>
    'This model was downloaded but its engine and context settings have not been reviewed. Set it up before starting.',
)
const errorText = computed(() => String(props.model?.last_error || '').trim())
const showStop = computed(
  () =>
    !isTaskModel.value &&
    (runtimeState.value.key === 'running' || runtimeState.value.key === 'starting'),
)
const stopLabel = computed(() => `Stop ${label.value}`)
const stopTooltip = computed(() =>
  runtimeState.value.key === 'starting' ? 'Cancel starting this model' : 'Stop this model',
)

/** One primary action per state; the label and action change together. */
const primary = computed(() => {
  const state = runtimeState.value
  if (isTaskModel.value)
    return {
      label: 'Configure',
      icon: 'pi pi-cog',
      severity: 'info',
      action: 'configure',
      tooltip: 'Configure task defaults, GPU profile and endpoint routing',
      ariaLabel: `Configure ${label.value}`,
    }
  if (state.key === 'starting')
    return {
      label: 'Starting…',
      icon: 'pi pi-play',
      loading: true,
      disabled: true,
      busy: true,
      tooltip: 'Starting. Stop cancels this start.',
      ariaLabel: `${label.value} is starting`,
    }
  if (state.key === 'stopping')
    return {
      label: 'Stopping…',
      icon: 'pi pi-stop',
      loading: true,
      disabled: true,
      busy: true,
      tooltip: 'Stopping the model.',
      ariaLabel: `${label.value} is stopping`,
    }
  if (needsSetup.value && ['stopped', 'unknown', 'stale'].includes(state.key))
    return {
      label: 'Set up',
      icon: 'pi pi-cog',
      severity: 'info',
      action: 'configure',
      tooltip: setupHint.value,
      ariaLabel: `Set up ${label.value}`,
    }
  if (state.key === 'stopped') {
    return {
      label: 'Start',
      icon: 'pi pi-play',
      severity: 'success',
      action: 'start',
      tooltip: 'Start this model',
      ariaLabel: `Start ${label.value}`,
    }
  }
  if (state.key === 'running')
    return isAudio.value
      ? {
          label: 'Open Audio',
          icon: 'pi pi-volume-up',
          action: 'audio',
          tooltip: 'Open audio',
          ariaLabel: `Open audio for ${label.value}`,
        }
      : {
          label: 'Connect',
          icon: 'pi pi-link',
          action: 'connect',
          tooltip: 'Connect an app to this model',
          ariaLabel: `Connect ${label.value}`,
        }
  if (state.key === 'error')
    return {
      label: 'Retry start',
      icon: 'pi pi-replay',
      action: 'start',
      tooltip: 'Start this model again',
      ariaLabel: `Retry start for ${label.value}`,
      describedby: errorText.value ? errorId.value : undefined,
    }
  return {
    label: 'Refresh status',
    icon: 'pi pi-refresh',
    action: 'refresh',
    tooltip: 'Check the current status again',
    ariaLabel: `Refresh status for ${label.value}`,
  }
})

function focusTarget(componentRef) {
  const element = componentRef?.$el
  if (element && typeof element.focus === 'function') element.focus({ preventScroll: true })
}

/**
 * Remember the action the user activated so focus can follow the state change:
 * Start → Stop (while starting) → Connect / Retry start; Stop → Start.
 */
const pendingFocus = ref('')

function activate(action, event) {
  if (props.stopPropagation) event?.stopPropagation()
  if (['start', 'stop', 'refresh'].includes(action)) pendingFocus.value = action
  emit(action, action === 'connect' ? props.model : props.model?.id)
}

function onPrimary(event) {
  if (!primary.value.action) return
  activate(primary.value.action, event)
}

watch(
  () => runtimeState.value.key,
  async (key) => {
    const action = pendingFocus.value
    if (!action) return
    await nextTick()
    if (action === 'start') {
      if (key === 'starting') {
        focusTarget(stopRef.value)
        return
      }
      pendingFocus.value = ''
      focusTarget(primaryRef.value)
      return
    }
    if (action === 'stop') {
      if (key === 'stopping') return
      pendingFocus.value = ''
      focusTarget(primaryRef.value)
      return
    }
    pendingFocus.value = ''
    if (key !== 'stopping') focusTarget(primaryRef.value)
  },
)
</script>

<style scoped>
.model-actions {
  --model-action-height: 2.75rem;
  --model-action-gap: 0.375rem;

  display: flex;
  flex-direction: column;
  flex-wrap: nowrap;
  align-items: stretch;
  gap: var(--model-action-gap);
  inline-size: 18rem;
  max-inline-size: 100%;
  min-inline-size: 0;
}

.model-actions__status {
  display: flex;
  justify-content: flex-end;
  min-inline-size: 0;
}

.model-actions__setup-tag {
  white-space: nowrap;
  font-size: var(--text-xs, 0.75rem);
}

/* The primary owns its row; it stays full width without reserving dead space. */
.model-actions__primary {
  inline-size: 100%;
  min-inline-size: 0;
  height: var(--model-action-height);
  min-height: var(--model-action-height);
  padding-block: 0;
  padding-inline: 0.75rem;
  border-radius: var(--radius-md);
  font-size: var(--text-sm);
  white-space: nowrap;
}

.model-actions__primary :deep(.p-button-label) {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}

/* Equal-width cells, always one row, regardless of two or three actions. */
.model-actions__secondary {
  display: grid;
  grid-auto-flow: column;
  grid-auto-columns: minmax(0, 1fr);
  align-items: start;
  gap: var(--model-action-gap);
  inline-size: 100%;
  min-inline-size: 0;
}

/* Buttons and the details summary share one compact chip geometry. */
.model-actions .model-actions__secondary .model-actions__chip {
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.3rem;
  inline-size: 100%;
  min-inline-size: 0;
  height: var(--model-action-height);
  min-height: var(--model-action-height);
  margin: 0;
  padding-block: 0;
  padding-inline: 0.4rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: transparent;
  box-shadow: none;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-weight: 600;
  line-height: 1;
  white-space: nowrap;
  cursor: pointer;
  user-select: none;
  list-style: none;
  transition:
    border-color 0.15s ease,
    background 0.15s ease,
    color 0.15s ease;
}

.model-actions .model-actions__secondary .model-actions__chip :deep(.p-button-label) {
  overflow: hidden;
  text-overflow: ellipsis;
}

.model-actions .model-actions__secondary .model-actions__chip:enabled:hover {
  border-color: var(--border-secondary);
  background: var(--hover-bg);
  color: var(--text-primary);
}

.model-actions .model-actions__secondary .model-actions__chip:focus-visible {
  outline: 2px solid var(--accent-cyan);
  outline-offset: 2px;
}

.model-actions .model-actions__secondary .model-actions__chip--stop {
  color: var(--status-error);
  border-color: color-mix(in srgb, var(--status-error) 40%, var(--border-primary));
  background: color-mix(in srgb, var(--status-error) 10%, transparent);
}

.model-actions .model-actions__secondary .model-actions__chip--stop:enabled:hover {
  color: var(--status-error);
  border-color: var(--status-error);
  background: color-mix(in srgb, var(--status-error) 16%, transparent);
}

[data-theme='light'] .model-actions .model-actions__secondary .model-actions__chip--stop {
  color: #b91c1c;
}

[data-theme='light']
  .model-actions
  .model-actions__secondary
  .model-actions__chip--stop:enabled:hover {
  color: #991b1b;
}

.model-actions .model-actions__secondary .model-actions__chip--configure,
.model-actions .model-actions__secondary .model-actions__chip--audio {
  color: var(--accent-cyan);
  border-color: color-mix(in srgb, var(--accent-cyan) 36%, var(--border-primary));
  background: color-mix(in srgb, var(--accent-cyan) 8%, transparent);
}

.model-actions .model-actions__secondary .model-actions__chip--configure:enabled:hover,
.model-actions .model-actions__secondary .model-actions__chip--audio:enabled:hover {
  color: var(--accent-cyan);
  border-color: var(--accent-cyan);
  background: color-mix(in srgb, var(--accent-cyan) 14%, transparent);
}

.model-actions__menu {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0;
  min-inline-size: 0;
}

.model-actions__menu[open] {
  gap: 0.35rem;
}

.model-actions .model-actions__menu > summary:hover {
  border-color: var(--border-secondary);
  background: var(--hover-bg);
  color: var(--text-primary);
}

.model-actions__menu summary::-webkit-details-marker {
  display: none;
}

/* The panel stays in flow so the card grows instead of clipping the menu. */
.model-actions__menu-panel {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 0.25rem;
  inline-size: max-content;
  min-inline-size: 10rem;
}

.model-actions__menu-panel button {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  inline-size: 100%;
  margin: 0;
  padding: 0.3rem 0.5rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  background: var(--bg-secondary);
  color: var(--text-primary);
  cursor: pointer;
  font: inherit;
  font-size: var(--text-xs);
  text-align: start;
}

.model-actions__menu-panel .model-actions__delete {
  color: var(--status-error);
}

.model-actions__menu-panel .model-actions__connect-menu {
  display: none;
  color: var(--accent-cyan);
}

.model-actions__error {
  margin: 0;
  max-inline-size: 22rem;
  overflow: hidden;
  color: var(--status-error, #f87171);
  font-size: var(--text-xs, 0.75rem);
  line-height: 1.25;
  text-align: right;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* Compact list rows keep the old icon-only, single-line action strip. */
.model-actions--compact {
  --model-action-height: 2rem;
  --model-action-gap: 0.25rem;

  flex-flow: row wrap;
  align-items: center;
  justify-content: flex-end;
  inline-size: auto;
}

.model-actions--compact .model-actions__status {
  flex: none;
}

.model-actions.model-actions--compact .model-actions__primary {
  flex: none;
  inline-size: auto;
  padding-inline: 0.55rem;
  font-size: var(--text-xs);
}

.model-actions--compact .model-actions__secondary {
  display: flex;
  flex: none;
  flex-wrap: nowrap;
  align-items: center;
  inline-size: auto;
}

.model-actions--compact .model-actions__secondary .model-actions__chip {
  flex: none;
  inline-size: 2rem;
  padding-inline: 0;
}

.model-actions--compact .model-actions__chip :deep(.p-button-icon) {
  margin: 0;
  font-size: 1rem;
}

.model-actions--compact .model-actions__menu {
  flex: none;
  position: relative;
  inline-size: 2rem;
}

.model-actions--compact .model-actions__menu[open] {
  z-index: 30;
}

.model-actions--compact .model-actions__menu-panel {
  position: absolute;
  z-index: 1;
  inset-block-start: calc(100% + 0.35rem);
  inset-inline-end: 0;
}

.model-actions--compact .model-actions__menu > summary {
  inline-size: 2rem;
  padding-inline: 0;
}

.model-actions--compact .model-actions__error {
  flex: 1 0 100%;
  max-inline-size: 100%;
}

/* The library view raises card buttons to a 2.5rem touch target on narrow
   screens. Match it on the summary so the secondary row stays one size. */
@media (max-width: 768px) {
  .model-actions:not(.model-actions--compact) .model-actions__secondary .model-actions__chip {
    min-block-size: 2.75rem;
  }

  .model-actions--compact {
    --model-action-height: 2.75rem;
  }

  .model-actions--compact .model-actions__secondary .model-actions__chip,
  .model-actions--compact .model-actions__menu,
  .model-actions--compact .model-actions__menu > summary {
    inline-size: 2.75rem;
  }
}

@media (max-width: 900px) {
  .model-actions:not(.model-actions--compact) .model-actions__primary--connect {
    display: none;
  }

  .model-actions:not(.model-actions--compact)
    .model-actions__menu-panel
    .model-actions__connect-menu {
    display: flex;
  }
}

@media (max-width: 600px) {
  .model-actions {
    --model-action-gap: 0.25rem;
  }

  .model-actions:not(.model-actions--compact) {
    flex-direction: row;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-end;
  }

  .model-actions:not(.model-actions--compact) .model-actions__status,
  .model-actions:not(.model-actions--compact) .model-actions__error {
    flex: 1 0 100%;
    max-inline-size: 100%;
    justify-content: flex-start;
  }

  .model-actions:not(.model-actions--compact) .model-actions__primary {
    flex: 1 1 7rem;
    inline-size: auto;
    min-inline-size: 0;
  }

  .model-actions:not(.model-actions--compact) .model-actions__secondary {
    display: flex;
    flex: 0 1 auto;
    flex-wrap: nowrap;
    gap: var(--model-action-gap);
    inline-size: auto;
    margin-inline-start: auto;
  }

  .model-actions:not(.model-actions--compact) .model-actions__secondary .model-actions__chip {
    flex: none;
    inline-size: 2.75rem;
    padding-inline: 0;
    gap: 0;
    font-size: 0;
  }

  .model-actions:not(.model-actions--compact)
    .model-actions__secondary
    .model-actions__chip
    :deep(.p-button-label),
  .model-actions:not(.model-actions--compact) .model-actions__more-label {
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

  .model-actions:not(.model-actions--compact)
    .model-actions__secondary
    .model-actions__chip
    :deep(.p-button-icon) {
    margin: 0;
    font-size: 1rem;
  }

  .model-actions__error {
    max-inline-size: 100%;
    text-align: left;
  }
}
</style>
