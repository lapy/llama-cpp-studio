<template>
  <div class="config-launch">
    <section class="launch-section" aria-labelledby="config-launch-command-title">
      <h3 id="config-launch-command-title" class="page-subheading">Command</h3>
      <div class="launch-command">
        <p class="page-form__hint launch-command__hint">
          Verify the exact launch command: Live preview uses the unsaved form, Saved command shows
          the published revision.
        </p>
        <div class="config-cmd-actions">
          <Button
            label="Live preview"
            icon="pi pi-eye"
            severity="secondary"
            outlined
            :loading="
              cmdPreview.unsavedLoading && cmdPreview.dialogVisible && cmdPreview.mode === 'unsaved'
            "
            @click="emit('open-cmd-preview', 'unsaved')"
          />
          <Button
            label="Saved command"
            icon="pi pi-terminal"
            severity="secondary"
            outlined
            :loading="cmdPreview.loading && cmdPreview.dialogVisible && cmdPreview.mode === 'saved'"
            @click="emit('open-cmd-preview', 'saved')"
          />
        </div>
      </div>
    </section>

    <div class="launch-panels">
      <section
        class="launch-section launch-panel"
        aria-labelledby="config-launch-environment-title"
      >
        <h3 id="config-launch-environment-title" class="page-subheading">
          Environment
          <span
            class="pi pi-info-circle param-info"
            role="img"
            tabindex="0"
            aria-label="About environment variables"
            v-tooltip.top.both="
              'Environment variables passed to this model process. CUDA_VISIBLE_DEVICES is set from the GPU control when NVIDIA GPUs are detected. LLAMA_STUDIO_* keys are reserved and ignored.'
            "
          />
        </h3>
        <p class="page-form__hint">Variables exported to the model process before it starts.</p>
        <div
          v-for="item in envRows"
          :key="item.originalIndex"
          class="runtime-env-row"
          :class="{ 'runtime-env-row--unset': envRowIsUnset(item) }"
        >
          <InputText
            :model-value="item.row.key"
            placeholder="VAR_NAME"
            class="runtime-env-key"
            aria-label="Environment variable name"
            @update:model-value="
              (v) =>
                emit('update-env-row', {
                  originalIndex: item.originalIndex,
                  field: 'key',
                  value: v,
                })
            "
          />
          <Select
            :model-value="item.row.mode || 'set'"
            :options="envModeOptions"
            option-label="label"
            option-value="value"
            class="runtime-env-mode"
            aria-label="Environment variable mode"
            @update:model-value="
              (v) =>
                emit('update-env-row', {
                  originalIndex: item.originalIndex,
                  field: 'mode',
                  value: v,
                })
            "
          />
          <InputText
            v-if="!envRowIsUnset(item)"
            :model-value="item.row.value"
            placeholder="value"
            class="runtime-env-value"
            aria-label="Environment variable value"
            @update:model-value="
              (v) =>
                emit('update-env-row', {
                  originalIndex: item.originalIndex,
                  field: 'value',
                  value: v,
                })
            "
          />
          <Button
            icon="pi pi-trash"
            severity="danger"
            text
            rounded
            type="button"
            :aria-label="`Remove variable ${item.row.key || item.originalIndex}`"
            class="runtime-env-remove"
            @click="emit('remove-env-row', item.originalIndex)"
          />
        </div>
        <Button
          label="Add variable"
          icon="pi pi-plus"
          severity="secondary"
          outlined
          type="button"
          class="launch-section__action"
          @click="emit('add-env-row')"
        />
      </section>

      <section
        class="launch-section launch-panel"
        aria-labelledby="config-launch-custom-arguments-title"
      >
        <h3 id="config-launch-custom-arguments-title" class="page-subheading">
          Custom arguments
          <span
            class="pi pi-info-circle param-info"
            role="img"
            tabindex="0"
            aria-label="About custom arguments"
            v-tooltip.top.both="'Raw CLI flags appended to the server command.'"
          />
        </h3>
        <p class="page-form__hint">Extra flags appended after Studio's generated parameters.</p>
        <Textarea
          :model-value="customArgs"
          rows="2"
          placeholder="e.g. --some-flag value --another-flag"
          aria-label="Custom arguments"
          class="w-full textarea-cli"
          autoResize
          @update:model-value="emit('update:customArgs', $event)"
        />
        <Button
          v-if="canImportCommand"
          label="Parse into parameters"
          icon="pi pi-sparkles"
          size="small"
          severity="secondary"
          outlined
          type="button"
          class="launch-section__action"
          @click="emit('parse-command', customArgs)"
        />
      </section>
    </div>

    <section
      v-if="showCompanionsCard"
      class="launch-section"
      aria-labelledby="config-launch-model-files-title"
    >
      <h3 id="config-launch-model-files-title" class="page-subheading">
        Model files
        <span
          class="pi pi-info-circle param-info"
          role="img"
          tabindex="0"
          aria-label="About model files"
          v-tooltip.top.both="
            'Attach a projector (mmproj), one draft model (MTP, DFlash, or DSpark), or Engram tables. Only one draft can be active.'
          "
        />
      </h3>
      <p class="page-form__hint">Optional weights fetched from this model's repository.</p>
      <div v-if="companionsLoading" class="companions-loading">Loading companion options…</div>
      <div v-else class="companions-grid">
        <div class="companion-field">
          <label class="page-form__label" for="config-mmproj-input">Projector (mmproj)</label>
          <div class="companion-field__row">
            <Select
              id="config-mmproj"
              input-id="config-mmproj-input"
              aria-label="Projector (mmproj)"
              v-model="selectedMmproj"
              :options="mmprojOptions"
              optionLabel="label"
              optionValue="value"
              class="w-full"
              :disabled="companionBusy"
              placeholder="None"
            />
            <Button
              label="Apply"
              :aria-label="`Apply projector for ${modelAccessibilityLabel}`"
              icon="pi pi-save"
              size="small"
              severity="success"
              outlined
              :loading="companionBusyField === 'mmproj'"
              :disabled="companionBusy || !mmprojSelectionChanged"
              @click="applyCompanion('mmproj')"
            />
          </div>
        </div>
        <div class="companion-field">
          <label class="page-form__label" for="config-mtp-input">MTP draft</label>
          <div class="companion-field__row">
            <Select
              id="config-mtp"
              input-id="config-mtp-input"
              aria-label="MTP draft"
              v-model="selectedMtp"
              :options="mtpOptions"
              optionLabel="label"
              optionValue="value"
              class="w-full"
              :disabled="companionBusy"
              placeholder="None"
              @update:model-value="onMtpSelected"
            />
            <Button
              label="Apply"
              :aria-label="`Apply MTP for ${modelAccessibilityLabel}`"
              icon="pi pi-save"
              size="small"
              severity="success"
              outlined
              :loading="companionBusyField === 'mtp'"
              :disabled="companionBusy || !mtpSelectionChanged"
              @click="applyCompanion('mtp')"
            />
          </div>
        </div>
        <div class="companion-field">
          <label class="page-form__label" for="config-dflash-input">DFlash draft</label>
          <div class="companion-field__row">
            <Select
              id="config-dflash"
              input-id="config-dflash-input"
              aria-label="DFlash draft"
              v-model="selectedDflash"
              :options="dflashOptions"
              optionLabel="label"
              optionValue="value"
              class="w-full"
              :disabled="companionBusy"
              placeholder="None"
              @update:model-value="onDflashSelected"
            />
            <Button
              label="Apply"
              :aria-label="`Apply DFlash for ${modelAccessibilityLabel}`"
              icon="pi pi-save"
              size="small"
              severity="success"
              outlined
              :loading="companionBusyField === 'dflash'"
              :disabled="companionBusy || !dflashSelectionChanged"
              @click="applyCompanion('dflash')"
            />
          </div>
        </div>
        <div class="companion-field">
          <label class="page-form__label" for="config-dspark-input">DSpark draft</label>
          <div class="companion-field__row">
            <Select
              id="config-dspark"
              input-id="config-dspark-input"
              aria-label="DSpark draft"
              v-model="selectedDspark"
              :options="dsparkOptions"
              optionLabel="label"
              optionValue="value"
              class="w-full"
              :disabled="companionBusy"
              placeholder="None"
              @update:model-value="onDsparkSelected"
            />
            <Button
              label="Apply"
              :aria-label="`Apply DSpark for ${modelAccessibilityLabel}`"
              icon="pi pi-save"
              size="small"
              severity="success"
              outlined
              :loading="companionBusyField === 'dspark'"
              :disabled="companionBusy || !dsparkSelectionChanged"
              @click="applyCompanion('dspark')"
            />
          </div>
        </div>
        <div
          v-if="(companionFiles.engram_files || []).length"
          class="companion-field companion-field--engram"
        >
          <label>Engram tables</label>
          <small class="config-muted-hint">
            These are swappable n-gram table shards; use the repo's set_split.py and rename the
            table to the target quant's table shard.
          </small>
          <ul class="engram-file-list">
            <li v-for="table in companionFiles.engram_files" :key="table.filename">
              <code>{{ table.label || table.filename }}</code>
              <span>{{ table.filename }}</span>
            </li>
          </ul>
        </div>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import Button from 'primevue/button'
import InputText from 'primevue/inputtext'
import Select from 'primevue/select'
import Textarea from 'primevue/textarea'
import { useToast } from 'primevue/usetoast'
import { useModelStore } from '@/stores/models'

const props = defineProps({
  model: { type: Object, default: null },
  customArgs: { type: String, default: '' },
  canImportCommand: { type: Boolean, default: false },
  envRows: { type: Array, default: () => [] },
  cmdPreview: { type: Object, default: () => ({}) },
})

const emit = defineEmits([
  'update:customArgs',
  'refresh-model',
  'parse-command',
  'open-cmd-preview',
  'add-env-row',
  'remove-env-row',
  'update-env-row',
])

const toast = useToast()
const modelStore = useModelStore()

const envModeOptions = [
  { label: 'Set value', value: 'set' },
  { label: 'Unset', value: 'unset' },
]

const companionsLoading = ref(false)
const companionBusyField = ref(null)
const companionFiles = ref({
  mmproj_files: [],
  mtp_files: [],
  dflash_files: [],
  dspark_files: [],
  engram_files: [],
})
const selectedMmproj = ref('')
const selectedMtp = ref('')
const selectedDflash = ref('')
const selectedDspark = ref('')

const modelFormat = computed(() =>
  String(props.model?.format || props.model?.model_format || 'gguf').toLowerCase(),
)
const modelAccessibilityLabel = computed(
  () => props.model?.display_name || props.model?.base_model_name || props.model?.id || 'model',
)
const showCompanionsCard = computed(
  () => modelFormat.value === 'gguf' && !!props.model?.huggingface_id,
)
const companionBusy = computed(() => !!companionBusyField.value)
const mmprojOptions = computed(() =>
  companionDropdownOptions(companionFiles.value.mmproj_files, 'mmproj'),
)
const mtpOptions = computed(() => companionDropdownOptions(companionFiles.value.mtp_files, 'mtp'))
const dflashOptions = computed(() =>
  companionDropdownOptions(companionFiles.value.dflash_files, 'dflash'),
)
const dsparkOptions = computed(() =>
  companionDropdownOptions(companionFiles.value.dspark_files, 'dspark'),
)
const mmprojSelectionChanged = computed(
  () => (selectedMmproj.value || '') !== (props.model?.mmproj_filename || ''),
)
const mtpSelectionChanged = computed(
  () => (selectedMtp.value || '') !== (props.model?.mtp_filename || ''),
)
const dflashSelectionChanged = computed(
  () => (selectedDflash.value || '') !== (props.model?.dflash_filename || ''),
)
const dsparkSelectionChanged = computed(
  () => (selectedDspark.value || '') !== (props.model?.dspark_filename || ''),
)

function envRowIsUnset(item) {
  return (item?.row?.mode || 'set') === 'unset'
}

function formatAxiosDetail(e) {
  const d = e?.response?.data?.detail
  if (typeof d === 'string') return d
  if (d && typeof d === 'object' && typeof d.message === 'string') return d.message
  if (Array.isArray(d)) {
    return d
      .map((x) =>
        typeof x === 'object' && x?.msg
          ? `${Array.isArray(x.loc) ? x.loc.join('.') : ''}: ${x.msg}`.replace(/^\.\s*/, '')
          : String(x),
      )
      .filter(Boolean)
      .join('; ')
  }
  if (d && typeof d === 'object' && typeof d.msg === 'string') return d.msg
  return e?.message || 'Request failed'
}

function companionDropdownOptions(files = [], kind = 'mmproj') {
  const none = { label: 'None', value: '', size: 0 }
  const options = (files || []).map((file) => {
    const filename = file.filename || file.value || ''
    let label = file.label || filename
    if (kind === 'mmproj') {
      const m = filename.match(/(F16|F32|BF16|Q\d[_A-Z0-9]*)/i)
      label = m ? m[1].toUpperCase() : filename
    }
    return { label, value: filename, size: file.size || 0 }
  })
  options.sort((a, b) => a.label.localeCompare(b.label))
  return [none, ...options]
}

function syncCompanionSelectionsFromModel() {
  selectedMmproj.value = props.model?.mmproj_filename || ''
  selectedMtp.value = props.model?.mtp_filename || ''
  selectedDflash.value = props.model?.dflash_filename || ''
  selectedDspark.value = props.model?.dspark_filename || ''
}

async function loadCompanions() {
  if (!showCompanionsCard.value || !props.model?.id) {
    companionFiles.value = {
      mmproj_files: [],
      mtp_files: [],
      dflash_files: [],
      dspark_files: [],
      engram_files: [],
    }
    return
  }
  companionsLoading.value = true
  try {
    const data = await modelStore.fetchModelCompanions(props.model.id)
    companionFiles.value = {
      mmproj_files: data?.mmproj_files || [],
      mtp_files: data?.mtp_files || [],
      dflash_files: data?.dflash_files || [],
      dspark_files: data?.dspark_files || [],
      engram_files: data?.engram_files || [],
    }
    syncCompanionSelectionsFromModel()
  } catch (e) {
    companionFiles.value = {
      mmproj_files: [],
      mtp_files: [],
      dflash_files: [],
      dspark_files: [],
      engram_files: [],
    }
    toast.add({
      severity: 'warn',
      summary: 'Companions',
      detail: formatAxiosDetail(e) || 'Could not load companion files from Hugging Face.',
      life: 4000,
    })
  } finally {
    companionsLoading.value = false
  }
}

function onMtpSelected(value) {
  selectedMtp.value = value || ''
  if (selectedMtp.value) {
    selectedDflash.value = ''
    selectedDspark.value = ''
  }
}

function onDflashSelected(value) {
  selectedDflash.value = value || ''
  if (selectedDflash.value) {
    selectedMtp.value = ''
    selectedDspark.value = ''
  }
}

function onDsparkSelected(value) {
  selectedDspark.value = value || ''
  if (selectedDspark.value) {
    selectedMtp.value = ''
    selectedDflash.value = ''
  }
}

async function applyCompanion(kind) {
  if (!props.model?.id || companionBusy.value) return
  companionBusyField.value = kind
  try {
    let response
    if (kind === 'mmproj') {
      const opt = mmprojOptions.value.find((o) => o.value === (selectedMmproj.value || ''))
      response = await modelStore.updateModelProjector(
        props.model.id,
        selectedMmproj.value || null,
        opt?.size || 0,
      )
    } else if (kind === 'mtp') {
      const opt = mtpOptions.value.find((o) => o.value === (selectedMtp.value || ''))
      response = await modelStore.updateModelMtp(
        props.model.id,
        selectedMtp.value || null,
        opt?.size || 0,
      )
      if (selectedMtp.value) selectedDflash.value = ''
    } else if (kind === 'dflash') {
      const opt = dflashOptions.value.find((o) => o.value === (selectedDflash.value || ''))
      response = await modelStore.updateModelDflash(
        props.model.id,
        selectedDflash.value || null,
        opt?.size || 0,
      )
      if (selectedDflash.value) selectedMtp.value = ''
    } else {
      const opt = dsparkOptions.value.find((o) => o.value === (selectedDspark.value || ''))
      response = await modelStore.updateModelDspark(
        props.model.id,
        selectedDspark.value || null,
        opt?.size || 0,
      )
      if (selectedDspark.value) {
        selectedMtp.value = ''
        selectedDflash.value = ''
      }
    }

    await modelStore.fetchModels()
    emit('refresh-model')

    if (response?.applied) {
      toast.add({
        severity: 'success',
        summary: 'Companion updated',
        detail: response.message || 'Applied',
        life: 3000,
      })
    } else {
      toast.add({
        severity: 'success',
        summary: 'Download started',
        detail: response?.message || 'Track progress in notifications',
        life: 3000,
      })
    }
  } catch (e) {
    toast.add({
      severity: 'error',
      summary: 'Companion update failed',
      detail: formatAxiosDetail(e) || e.message,
      life: 4000,
    })
  } finally {
    companionBusyField.value = null
  }
}

watch(() => props.model, syncCompanionSelectionsFromModel, { immediate: true })
watch(
  () => props.model?.id,
  () => {
    void loadCompanions()
  },
  { immediate: true },
)
</script>

<style scoped>
.config-launch {
  display: flex;
  flex-direction: column;
  gap: 0.85rem;
  min-width: 0;
}

/* One separator rhythm for the top-level sections; the first section (Command)
   starts flush with the Launch card. */
.config-launch > * + * {
  padding-top: 0.85rem;
  border-top: 1px solid var(--border-primary);
}

.launch-section {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  min-width: 0;
}

.launch-section__action {
  align-self: flex-start;
}

.launch-command {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem 1rem;
}

.launch-command__hint {
  flex: 1 1 20rem;
  margin: 0;
}

.config-cmd-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

/* Environment and Custom arguments share equal columns above the stacking
   breakpoint; below it they become consecutive sections. */
.launch-panels {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.85rem;
  min-width: 0;
}

.launch-panel + .launch-panel {
  padding-top: 0.85rem;
  border-top: 1px solid var(--border-primary);
}

.launch-panel {
  container-type: inline-size;
}

@media (min-width: 901px) {
  .launch-panels {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0;
  }

  .launch-panel:first-child {
    padding-right: 1.25rem;
  }

  .launch-panel + .launch-panel {
    padding-top: 0;
    padding-left: 1.25rem;
    border-top: 0;
    border-left: 1px solid var(--border-primary);
  }
}

/* Narrow panels stack key/mode/remove and put the value on its own full-width
   line; a wide panel fits all four controls on one row. */
.runtime-env-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto auto;
  grid-template-areas:
    'key mode remove'
    'value value value';
  gap: 0.45rem 0.5rem;
  align-items: center;
}

.runtime-env-row--unset {
  grid-template-areas: 'key mode remove';
}

.runtime-env-row :deep(.runtime-env-key) {
  grid-area: key;
  width: 100%;
  min-width: 0;
}

.runtime-env-row :deep(.runtime-env-mode) {
  grid-area: mode;
  justify-self: stretch;
}

.runtime-env-row :deep(.runtime-env-value) {
  grid-area: value;
  width: 100%;
  min-width: 0;
}

.runtime-env-row :deep(.runtime-env-remove) {
  grid-area: remove;
}

@container (min-width: 30rem) {
  .runtime-env-row {
    grid-template-columns: minmax(7rem, 1fr) 8.5rem minmax(8rem, 1.5fr) auto;
    grid-template-areas: 'key mode value remove';
    gap: 0.5rem;
  }
}

/* Four fields form a 2x2 grid above the stacking breakpoint instead of a
   ragged 3+1 row; the Engram list spans the full width beneath them. */
.companions-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 0.875rem;
}

.companion-field--engram {
  grid-column: 1 / -1;
}

@media (min-width: 901px) {
  .companions-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.companions-loading {
  color: var(--text-secondary);
  font-size: 0.875rem;
}

.companion-field {
  min-width: 0;
}

.companion-field__row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}

.companion-field__row :deep(.p-select) {
  flex: 1;
  min-width: 0;
}

.companion-field__row :deep(.p-button) {
  flex: none;
}

.engram-file-list {
  list-style: none;
  margin: 0.4rem 0 0;
  padding: 0;
  display: grid;
  gap: 0.3rem;
}

.engram-file-list li {
  display: flex;
  gap: 0.5rem;
  align-items: baseline;
  font-size: 0.75rem;
  color: var(--text-secondary);
  overflow-wrap: anywhere;
}
</style>
