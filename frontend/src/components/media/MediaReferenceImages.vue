<template>
  <div class="media-references">
    <div class="media-references__head">
      <span id="media-references-label" class="page-form__label">Reference images</span>
      <span id="media-references-count" class="media-references__count" aria-live="polite"
        >{{ references.length }} / {{ max }}</span
      >
    </div>

    <div
      class="media-dropzone"
      :class="{
        'media-dropzone--dragging': dragging,
        'media-dropzone--disabled': disabled || atLimit,
      }"
      role="group"
      aria-labelledby="media-references-label"
      aria-describedby="media-references-help media-references-count"
      data-testid="reference-dropzone"
      @dragenter.prevent="onDragEnter"
      @dragover.prevent
      @dragleave.prevent="dragging = false"
      @drop.prevent="onDropFiles"
    >
      <i class="pi pi-images media-dropzone__icon" aria-hidden="true" />
      <p class="media-dropzone__text">Drop PNG, JPEG, or WebP images here, or choose files.</p>
      <input
        ref="fileInput"
        type="file"
        class="sr-only"
        accept="image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp"
        multiple
        tabindex="-1"
        :disabled="disabled"
        aria-label="Upload reference images"
        @change="onPick"
      />
      <Button
        label="Add images"
        icon="pi pi-upload"
        size="small"
        severity="secondary"
        outlined
        type="button"
        :loading="uploading"
        :disabled="disabled || atLimit || uploading"
        @click="openPicker"
      />
      <p id="media-references-help" class="page-form__hint">
        Up to {{ max }} image{{ max === 1 ? '' : 's' }}. Choose a thumbnail to insert its picture
        reference at the prompt cursor.
      </p>
      <p v-if="uploading" class="page-form__hint" role="status">Uploading reference images…</p>
    </div>

    <p
      v-if="atLimit"
      class="page-form__hint media-references__limit"
      role="status"
      data-testid="reference-limit"
    >
      Reference limit reached ({{ max }}).
    </p>

    <p v-if="error" class="page-form__error media-references__error" role="alert">
      <span>{{ error }}</span>
      <button
        type="button"
        class="media-references__dismiss"
        aria-label="Dismiss reference image error"
        @click="$emit('dismiss-error')"
      >
        Dismiss
      </button>
    </p>

    <ol
      v-if="references.length"
      class="media-references__list"
      aria-label="Selected reference images"
    >
      <li
        v-for="(reference, index) in references"
        :key="reference.asset_id || index"
        class="media-ref"
        :class="{ 'media-ref--dragging': dragIndex === index }"
        :data-asset-id="reference.asset_id"
        draggable="true"
        @dragstart="onDragStart(index, $event)"
        @dragover="onDragOverChip($event)"
        @drop.stop.prevent="onDropOnChip(index, $event)"
        @dragend="onDragEnd"
      >
        <button
          type="button"
          class="media-ref__insert"
          :aria-label="`Insert Picture ${index + 1} at prompt cursor`"
          :disabled="disabled"
          @click="insert(index)"
        >
          <img
            class="media-ref__thumb"
            :src="thumbUrl(reference)"
            :alt="`Picture ${index + 1}`"
            :title="reference.filename || `Picture ${index + 1}`"
          />
          <span class="media-ref__label">Picture {{ index + 1 }}</span>
          <span class="media-ref__hint">Insert</span>
        </button>
        <div class="media-ref__actions">
          <Button
            icon="pi pi-arrow-left"
            text
            rounded
            size="small"
            severity="secondary"
            type="button"
            :aria-label="`Move Picture ${index + 1} earlier`"
            :disabled="disabled || index === 0"
            @click="move(index, -1)"
          />
          <Button
            icon="pi pi-arrow-right"
            text
            rounded
            size="small"
            severity="secondary"
            type="button"
            :aria-label="`Move Picture ${index + 1} later`"
            :disabled="disabled || index === references.length - 1"
            @click="move(index, 1)"
          />
          <Button
            icon="pi pi-times"
            text
            rounded
            size="small"
            severity="danger"
            type="button"
            :aria-label="`Remove Picture ${index + 1}`"
            :disabled="disabled"
            @click="remove(index)"
          />
        </div>
      </li>
    </ol>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import Button from 'primevue/button'
import { mediaAssetUrl } from '@/api/media'

const props = defineProps({
  modelValue: { type: Array, default: () => [] },
  max: { type: Number, required: true },
  uploading: { type: Boolean, default: false },
  disabled: { type: Boolean, default: false },
  error: { type: String, default: '' },
})

const emit = defineEmits(['update:modelValue', 'insert', 'files', 'dismiss-error'])

const fileInput = ref(null)
const dragging = ref(false)
const dragIndex = ref(null)

const references = computed(() => (Array.isArray(props.modelValue) ? props.modelValue : []))
const atLimit = computed(() => references.value.length >= props.max)

function thumbUrl(reference) {
  if (reference?.url) return reference.url
  return reference?.asset_id ? mediaAssetUrl(reference.asset_id) : ''
}

function openPicker() {
  if (props.disabled || props.uploading || atLimit.value) return
  fileInput.value?.click()
}

function submitFiles(files) {
  if (props.disabled || props.uploading) return
  const list = Array.from(files || []).filter(Boolean)
  if (list.length) emit('files', list)
}

function onPick(event) {
  const input = event.target
  const files = input?.files
  submitFiles(files)
  if (input) input.value = ''
}

function onDragEnter() {
  if (props.disabled || props.uploading) return
  dragging.value = true
}

function onDropFiles(event) {
  dragging.value = false
  if (dragIndex.value !== null) {
    dragIndex.value = null
    return
  }
  submitFiles(event.dataTransfer?.files)
}

function insert(index) {
  if (props.disabled) return
  emit('insert', index)
}

function move(index, delta) {
  if (props.disabled) return
  const target = index + delta
  const list = references.value.slice()
  if (target < 0 || target >= list.length) return
  const [item] = list.splice(index, 1)
  list.splice(target, 0, item)
  emit('update:modelValue', list)
}

function remove(index) {
  if (props.disabled) return
  emit(
    'update:modelValue',
    references.value.filter((_, current) => current !== index),
  )
}

function onDragStart(index, event) {
  if (props.disabled) return
  dragIndex.value = index
  const transfer = event?.dataTransfer
  if (transfer) {
    try {
      transfer.effectAllowed = 'move'
      transfer.setData?.('text/plain', String(index))
    } catch {
      // Some drag implementations expose a read-only dataTransfer in tests.
    }
  }
}

function onDragOverChip(event) {
  if (dragIndex.value === null) return
  event.preventDefault()
  if (event.dataTransfer) event.dataTransfer.dropEffect = 'move'
}

function onDropOnChip(index, event) {
  event.stopPropagation()
  const source = dragIndex.value
  dragIndex.value = null
  if (source === null || source === index) return
  const list = references.value.slice()
  if (source < 0 || source >= list.length) return
  const [item] = list.splice(source, 1)
  list.splice(Math.min(index, list.length), 0, item)
  emit('update:modelValue', list)
}

function onDragEnd() {
  dragIndex.value = null
  dragging.value = false
}
</script>

<style scoped>
.media-references {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  min-width: 0;
}

.media-references__head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.75rem;
}

.media-references__count {
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.media-dropzone {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.5rem;
  padding: 0.9rem 0.75rem;
  border: 1px dashed var(--border-secondary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 70%, transparent);
  text-align: center;
  transition:
    border-color var(--transition-fast),
    background var(--transition-fast);
}

.media-dropzone--dragging {
  border-color: var(--accent-primary);
  background: var(--status-info-soft);
}

.media-dropzone--disabled {
  opacity: 0.72;
}

.media-dropzone__icon {
  color: var(--text-secondary);
  font-size: 1.1rem;
}

.media-dropzone__text {
  margin: 0;
  color: var(--text-primary);
  font-size: var(--text-sm);
}

.media-dropzone .page-form__hint {
  max-width: 42ch;
}

.media-references__limit {
  margin: 0;
}

.media-references__error {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
}

.media-references__dismiss {
  padding: 0;
  border: 0;
  background: transparent;
  color: var(--accent-primary);
  font: inherit;
  text-decoration: underline;
  cursor: pointer;
}

.media-references__dismiss:focus-visible {
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
}

.media-references__list {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.media-ref {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem;
  padding: 0.35rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: var(--bg-surface);
  cursor: grab;
}

.media-ref--dragging {
  border-color: var(--accent-primary);
  opacity: 0.7;
}

.media-ref__insert {
  display: inline-flex;
  flex: 1 1 10rem;
  align-items: center;
  gap: 0.55rem;
  min-width: 0;
  min-height: 2.75rem;
  padding: 0.2rem 0.35rem;
  border: 1px solid transparent;
  border-radius: var(--radius-sm);
  background: transparent;
  color: var(--text-primary);
  font: inherit;
  text-align: left;
  cursor: pointer;
}

.media-ref__insert:hover {
  background: var(--hover-bg);
}

.media-ref__insert:focus-visible {
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
}

.media-ref__insert:disabled {
  cursor: not-allowed;
  opacity: 0.6;
}

.media-ref__thumb {
  flex: 0 0 auto;
  width: 3.25rem;
  height: 3.25rem;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  background: var(--bg-tertiary);
  object-fit: cover;
}

.media-ref__label {
  font-size: var(--text-sm);
  font-weight: 600;
  white-space: nowrap;
}

.media-ref__hint {
  margin-left: auto;
  padding: 0.1rem 0.45rem;
  border: 1px solid var(--border-primary);
  border-radius: 999px;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  white-space: nowrap;
}

.media-ref__actions {
  display: inline-flex;
  align-items: center;
  gap: 0.05rem;
}

.media-ref__actions .p-button {
  min-width: 2rem;
  min-height: 2rem;
}

@media (prefers-reduced-motion: reduce) {
  .media-dropzone {
    transition: none;
  }
}

@media (max-width: 480px) {
  .media-ref__insert {
    flex-basis: 100%;
  }

  .media-ref__actions {
    margin-left: auto;
  }
}
</style>
