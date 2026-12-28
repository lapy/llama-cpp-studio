<template>
  <article class="media-card" :aria-labelledby="`media-card-${job.id}-title`" :data-job-id="job.id">
    <div class="media-card__stage">
      <video
        v-if="isVideo"
        class="media-card__media"
        :src="artifactUrl"
        controls
        playsinline
        preload="metadata"
        :aria-label="`${kindLabel} preview`"
      ></video>
      <img
        v-else
        class="media-card__media"
        :src="artifactUrl"
        :alt="imageAlt"
        loading="lazy"
        decoding="async"
      />
    </div>
    <div class="media-card__body">
      <component :is="headingTag" :id="`media-card-${job.id}-title`" class="media-card__title">
        {{ title }}
      </component>
      <p v-if="prompt" class="media-card__prompt">{{ prompt }}</p>
      <p v-if="badges.length" class="media-card__badges" aria-label="Output details">
        <template v-for="(badge, index) in badges" :key="badge.key">
          <span class="media-card__badge">{{ badge.label }}</span>
          <span v-if="index < badges.length - 1" class="media-card__dot" aria-hidden="true">
            ·
          </span>
        </template>
      </p>
      <div class="media-card__actions">
        <a
          class="p-button p-button-sm p-button-secondary p-button-outlined media-card__download"
          :href="artifactUrl"
          :download="downloadName"
          :aria-label="`Download ${downloadName}`"
          data-testid="gallery-download"
        >
          <i class="pi pi-download" aria-hidden="true" />
          <span>Download</span>
        </a>
        <Button
          label="Reuse Params"
          icon="pi pi-replay"
          size="small"
          severity="secondary"
          outlined
          type="button"
          :aria-label="`Reuse Params from ${title} (job ${shortId})`"
          :disabled="deleting"
          data-testid="gallery-reuse"
          @click="$emit('reuse', job)"
        />
        <Button
          label="Delete"
          icon="pi pi-trash"
          size="small"
          severity="danger"
          outlined
          type="button"
          :aria-label="`Delete ${title} (job ${shortId})`"
          :loading="deleting"
          :disabled="deleting"
          data-testid="gallery-delete"
          @click="$emit('delete', job)"
        />
      </div>
    </div>
  </article>
</template>

<script setup>
import { computed } from 'vue'
import Button from 'primevue/button'
import {
  artifactUrlForJob,
  downloadFilenameForJob,
  mediaBadgesForJob,
  mediaKindForJob,
  mediaKindLabel,
  promptForJob,
} from './mediaFormat'

const props = defineProps({
  job: { type: Object, required: true },
  preset: { type: Object, default: null },
  gpuProfiles: { type: Array, default: () => [] },
  deleting: { type: Boolean, default: false },
  headingTag: {
    type: String,
    default: 'h3',
    validator: (value) => /^h[1-6]$/.test(value),
  },
})

defineEmits(['reuse', 'delete'])

const kindLabel = computed(() => mediaKindLabel(props.preset, props.job))
const isVideo = computed(() => mediaKindForJob(props.job, props.preset) === 'video')
const artifactUrl = computed(() => artifactUrlForJob(props.job))
const title = computed(
  () => String(props.preset?.label || '').trim() || kindLabel.value || 'Completed media',
)
const shortId = computed(() => String(props.job?.id || '').slice(0, 8))
const prompt = computed(() => promptForJob(props.job))
const badges = computed(() =>
  mediaBadgesForJob(props.job, {
    preset: props.preset,
    gpuProfiles: props.gpuProfiles,
  }),
)
const downloadName = computed(() => downloadFilenameForJob(props.job, props.preset))
const imageAlt = computed(() => {
  const text = prompt.value.trim()
  const kind = kindLabel.value.toLowerCase() || 'media'
  return text ? `Generated ${kind}: ${text}` : `Generated ${kind}`
})
</script>

<style scoped>
.media-card {
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  min-width: 0;
  overflow: hidden;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 78%, transparent);
}

.media-card__stage {
  display: flex;
  align-items: center;
  justify-content: center;
  aspect-ratio: 16 / 9;
  overflow: hidden;
  border-bottom: 1px solid var(--border-primary);
  background: var(--bg-primary);
}

.media-card__media {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
  background: var(--bg-primary);
}

.media-card__body {
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  gap: 0.4rem;
  min-width: 0;
  padding: 0.65rem;
}

.media-card__title {
  margin: 0;
  color: var(--text-primary);
  font-size: var(--text-sm);
  font-weight: 650;
  line-height: 1.35;
  overflow-wrap: anywhere;
}

.media-card__prompt {
  display: -webkit-box;
  margin: 0;
  overflow: hidden;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  line-height: 1.45;
  overflow-wrap: anywhere;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 3;
  line-clamp: 3;
}

.media-card__badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.15rem 0.35rem;
  margin: 0;
  color: var(--text-secondary);
  font-size: var(--text-xs);
  font-variant-numeric: tabular-nums;
}

.media-card__dot {
  color: var(--text-muted);
}

.media-card__actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
  margin-top: auto;
  padding-top: 0.35rem;
}

.media-card__download {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  text-decoration: none;
}

.media-card__download:focus-visible {
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
}

.media-card__actions .p-button,
.media-card__download {
  flex: 1 1 auto;
  justify-content: center;
}

@media (max-width: 480px) {
  .media-card__actions .p-button,
  .media-card__download {
    flex-basis: 100%;
  }
}
</style>
