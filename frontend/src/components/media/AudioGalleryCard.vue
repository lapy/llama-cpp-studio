<template>
  <article class="media-card media-card--audio" :aria-labelledby="titleId" :data-audio-id="item.id">
    <div class="media-card__stage media-card__stage--audio">
      <span class="media-card__audio-mark" aria-hidden="true">
        <i class="pi pi-volume-up" />
      </span>
      <audio
        class="media-card__audio"
        controls
        preload="metadata"
        :src="item.url"
        :aria-label="`${title} audio`"
        data-testid="audio-gallery-player"
      ></audio>
    </div>
    <div class="media-card__body">
      <component :is="headingTag" :id="titleId" class="media-card__title">
        {{ title }}
      </component>
      <p v-if="summary" class="media-card__prompt">{{ summary }}</p>
      <p v-if="badges.length" class="media-card__badges" aria-label="Audio details">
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
          :href="item.url"
          :download="downloadName"
          :aria-label="`Download ${downloadName}`"
          data-testid="audio-gallery-download"
        >
          <i class="pi pi-download" aria-hidden="true" />
          <span>Download</span>
        </a>
        <Button
          v-if="canOpen"
          label="Open audio"
          icon="pi pi-external-link"
          size="small"
          severity="secondary"
          outlined
          type="button"
          :aria-label="`Open audio for ${title}`"
          :disabled="deleting"
          data-testid="audio-gallery-open"
          @click="$emit('open', item)"
        />
        <Button
          label="Delete"
          icon="pi pi-trash"
          size="small"
          severity="danger"
          outlined
          type="button"
          :aria-label="`Delete audio result ${title}`"
          :loading="deleting"
          :disabled="deleting"
          data-testid="audio-gallery-delete"
          @click="$emit('delete', item)"
        />
      </div>
    </div>
  </article>
</template>

<script setup>
import { computed } from 'vue'
import Button from 'primevue/button'
import {
  audioResultBadges,
  audioResultDownloadName,
  audioResultSummary,
  audioResultTitle,
} from './audioGalleryFormat'

const props = defineProps({
  item: { type: Object, required: true },
  deleting: { type: Boolean, default: false },
  headingTag: {
    type: String,
    default: 'h4',
    validator: (value) => /^h[1-6]$/.test(value),
  },
})

defineEmits(['delete', 'open'])

const title = computed(() => audioResultTitle(props.item))
const summary = computed(() => audioResultSummary(props.item))
const badges = computed(() => audioResultBadges(props.item))
const downloadName = computed(() => audioResultDownloadName(props.item))
const titleId = computed(() => `audio-result-${props.item?.id || 'item'}-title`)
const canOpen = computed(() => Boolean(props.item?.model_id || props.item?.task))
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
  border-bottom: 1px solid var(--border-primary);
  background: var(--bg-primary);
}

.media-card__stage--audio {
  gap: 0.6rem;
  min-height: 4.75rem;
  padding: 0.7rem 0.75rem;
}

.media-card__audio-mark {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  width: 2.1rem;
  height: 2.1rem;
  border-radius: 999px;
  background: var(--accent-cyan-soft);
  color: var(--accent-primary);
  font-size: 0.95rem;
}

.media-card__audio {
  width: 100%;
  min-width: 0;
  height: 2.5rem;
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
