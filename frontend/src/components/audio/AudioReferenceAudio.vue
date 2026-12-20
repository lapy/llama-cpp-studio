<template>
  <div class="reference-audio">
    <div class="tts-subsection__head">
      <h3 class="page-subheading">Reference audio</h3>
      <div class="reference-audio-actions">
        <input
          ref="uploadInput"
          type="file"
          accept=".wav,audio/wav,audio/x-wav"
          class="reference-audio-upload-input"
          @change="onFileSelected"
        />
        <Button
          label="Upload WAV"
          icon="pi pi-upload"
          size="small"
          severity="secondary"
          outlined
          type="button"
          :loading="uploading"
          v-tooltip.top="'Max 60 MB per file'"
          @click="uploadInput?.click()"
        />
        <Button
          icon="pi pi-refresh"
          size="small"
          severity="secondary"
          text
          rounded
          type="button"
          aria-label="Refresh reference audio list"
          :loading="loading"
          @click="load"
        />
      </div>
    </div>

    <div v-if="loadError" class="config-muted-hint" role="alert">
      <span>Could not load reference audio: {{ loadError }}</span>
      <Button label="Retry" size="small" outlined @click="load" />
    </div>
    <div v-else-if="loading && !items.length" class="config-muted-hint">
      Loading reference audio…
    </div>
    <div v-else-if="!items.length" class="config-muted-hint">No reference audio uploaded yet.</div>
    <div v-else class="reference-audio-list">
      <div v-for="item in items" :key="item.path" class="reference-audio-row">
        <div class="reference-audio-row__meta">
          <code class="reference-audio-row__path">
            {{ item.display_path || item.relative_path || item.path }}
          </code>
          <span class="reference-audio-row__size">{{ formatBytes(item.size_bytes) }}</span>
          <Tag
            v-for="usage in item.used_by || []"
            :key="`${item.path}-${usage}`"
            :value="usage"
            severity="info"
          />
        </div>
        <div v-if="pendingDelete?.filename === item.filename" class="reference-audio-row__actions">
          <span class="reference-audio-row__size">
            Delete {{ item.filename }}? This cannot be undone.
          </span>
          <Button
            label="Confirm delete"
            size="small"
            severity="danger"
            :loading="deleting === item.filename"
            @click="confirmDelete(item)"
          />
          <Button label="Cancel" size="small" text @click="pendingDelete = null" />
        </div>
        <div v-else class="reference-audio-row__actions">
          <Button
            v-if="supportsVoicePresets && presets.length"
            label="Use in preset"
            :aria-label="`Use ${item.filename} in a preset`"
            icon="pi pi-link"
            size="small"
            text
            type="button"
            @click="beginLink(item)"
          />
          <Button
            icon="pi pi-trash"
            severity="danger"
            text
            rounded
            type="button"
            :aria-label="`Delete ${item.filename}`"
            :loading="deleting === item.filename"
            @click="pendingDelete = item"
          />
        </div>
      </div>
    </div>

    <div v-if="linkItem" class="reference-audio-link">
      <label :for="linkSelectId">Preset for {{ linkItem.filename }}</label>
      <select :id="linkSelectId" v-model="targetPreset" class="field">
        <option v-for="preset in presets" :key="preset.name" :value="preset.name">
          {{ preset.name }}
        </option>
      </select>
      <small class="page-form__hint">
        Applying replaces this preset's reference fields with the selected file.
      </small>
      <div class="reference-audio-row__actions">
        <Button label="Apply to preset" size="small" :disabled="!targetPreset" @click="applyLink" />
        <Button label="Cancel" size="small" text @click="linkItem = null" />
      </div>
    </div>
  </div>
</template>

<script setup>
import { onUnmounted, ref, watch } from 'vue'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import { useToast } from 'primevue/usetoast'
import { useModelStore } from '@/stores/models'

const props = defineProps({
  modelId: { type: String, default: '' },
  items: { type: Array, default: () => [] },
  presets: { type: Array, default: () => [] },
  supportsVoicePresets: { type: Boolean, default: false },
})
const emit = defineEmits(['update:items', 'use-in-preset'])

const MAX_BYTES = 60 * 1024 * 1024
const LINK_SELECT_ID = 'reference-audio-preset-target'
const toast = useToast()
const modelStore = useModelStore()
const uploadInput = ref(null)
const loading = ref(false)
const uploading = ref(false)
const deleting = ref('')
const loadError = ref('')
const pendingDelete = ref(null)
const linkItem = ref(null)
const targetPreset = ref('')
const linkSelectId = LINK_SELECT_ID
let epoch = 0
let disposed = false

function formatBytes(bytes) {
  const value = Number(bytes) || 0
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / (1024 * 1024)).toFixed(1)} MB`
}

async function load() {
  if (!props.modelId || disposed) return
  const current = ++epoch
  loading.value = true
  loadError.value = ''
  try {
    const items = await modelStore.listReferenceAudio(props.modelId)
    if (current !== epoch || disposed) return
    emit('update:items', Array.isArray(items) ? items : [])
  } catch (error) {
    if (current !== epoch || disposed) return
    loadError.value = error?.response?.data?.detail || error?.message || String(error)
  } finally {
    if (current === epoch && !disposed) loading.value = false
  }
}

async function onFileSelected(event) {
  const file = event.target.files?.[0]
  event.target.value = ''
  if (!file || !props.modelId) return
  if (file.size > MAX_BYTES) {
    toast.add({
      severity: 'warn',
      summary: 'Upload too large',
      detail: `Reference WAVs must be ${formatBytes(MAX_BYTES)} or smaller.`,
      life: 5000,
    })
    return
  }
  uploading.value = true
  try {
    const saved = await modelStore.uploadReferenceAudio(props.modelId, file)
    if (disposed) return
    await load()
    if (disposed) return
    toast.add({
      severity: 'success',
      summary: 'Reference audio uploaded',
      detail: saved?.path
        ? `Saved as ${saved.display_path || saved.relative_path || saved.path}`
        : undefined,
      life: 3500,
    })
  } catch (error) {
    if (disposed) return
    toast.add({
      severity: 'error',
      summary: 'Upload failed',
      detail: error?.response?.data?.detail || error?.message || String(error),
      life: 5000,
    })
  } finally {
    if (!disposed) uploading.value = false
  }
}

async function confirmDelete(item) {
  if (!props.modelId || !item?.filename) return
  deleting.value = item.filename
  try {
    await modelStore.deleteReferenceAudio(props.modelId, item.filename)
    if (disposed) return
    pendingDelete.value = null
    await load()
    if (disposed) return
    toast.add({
      severity: 'success',
      summary: 'Reference audio deleted',
      detail: item.display_path || item.relative_path || item.path,
      life: 3000,
    })
  } catch (error) {
    if (disposed) return
    toast.add({
      severity: 'error',
      summary: 'Delete failed',
      detail: error?.response?.data?.detail || error?.message || String(error),
      life: 6000,
    })
  } finally {
    if (!disposed) deleting.value = ''
  }
}

function beginLink(item) {
  pendingDelete.value = null
  linkItem.value = item
  targetPreset.value = props.presets[0]?.name || ''
}

function applyLink() {
  if (!linkItem.value || !targetPreset.value) return
  emit('use-in-preset', { item: linkItem.value, presetName: targetPreset.value })
  linkItem.value = null
}

watch(
  () => props.modelId,
  (id) => {
    if (id) void load()
    else {
      epoch += 1
      emit('update:items', [])
      loading.value = false
    }
  },
  { immediate: true },
)

defineExpose({ load })

onUnmounted(() => {
  disposed = true
  epoch += 1
})
</script>

<style scoped>
.reference-audio-actions {
  display: flex;
  align-items: center;
  gap: 0.35rem;
}

.reference-audio-upload-input {
  display: none;
}

.reference-audio-list {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.reference-audio-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  padding: 0.55rem 0.65rem;
  border: 1px solid var(--border-primary, #2a2f45);
  border-radius: var(--radius-md, 0.5rem);
  background: var(--bg-surface, rgba(255, 255, 255, 0.02));
}

.reference-audio-row__meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  min-width: 0;
}

.reference-audio-row__path {
  font-size: var(--text-xs);
}

.reference-audio-row__size {
  font-size: var(--text-xs);
  color: var(--text-secondary, #9ca3af);
}

.reference-audio-row__actions {
  display: flex;
  align-items: center;
  gap: 0.25rem;
  flex-shrink: 0;
}

.reference-audio-link {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  padding: 0.65rem;
  border: 1px solid var(--border-primary, #2a2f45);
  border-radius: var(--radius-md, 0.5rem);
}
</style>
