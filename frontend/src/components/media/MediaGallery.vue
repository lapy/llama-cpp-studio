<template>
  <component :is="bare ? 'div' : PageSection" v-bind="rootProps">
    <template #meta>
      <Tag v-if="!bare && total" :value="`${total} completed`" severity="secondary" />
    </template>
    <template #actions>
      <Button
        v-if="!bare"
        icon="pi pi-refresh"
        label="Refresh gallery"
        size="small"
        severity="secondary"
        text
        type="button"
        :loading="loading"
        :disabled="loading"
        @click="$emit('refresh')"
      />
    </template>

    <StateBanner v-if="!bare && error" severity="error" data-testid="gallery-error">
      {{ error }}
      <template #actions>
        <Button
          label="Retry gallery"
          icon="pi pi-refresh"
          size="small"
          type="button"
          :loading="loading"
          @click="$emit('refresh')"
        />
      </template>
    </StateBanner>
    <StateBanner v-if="!bare && actionError" severity="error" data-testid="gallery-action-error">
      {{ actionError }}
      <template #actions>
        <Button label="Dismiss" size="small" text type="button" @click="$emit('dismiss-error')" />
      </template>
    </StateBanner>

    <LoadingState v-if="loading && !jobs.length" inline small message="Loading completed media…" />
    <EmptyState
      v-else-if="!jobs.length && !error"
      icon="pi pi-images"
      :heading-tag="headingTag"
      :title="emptyTitle"
      :description="emptyDescription"
    />
    <template v-else-if="jobs.length">
      <ul class="media-gallery__grid" aria-label="Completed media jobs">
        <li v-for="job in jobs" :key="job.id" class="media-gallery__item">
          <article
            class="media-card"
            :aria-labelledby="`media-card-${job.id}-title`"
            :data-job-id="job.id"
          >
            <div class="media-card__stage">
              <video
                v-if="isVideo(job)"
                class="media-card__media"
                :src="artifactUrl(job)"
                controls
                playsinline
                preload="metadata"
                :aria-label="`${kindLabel(job)} preview`"
              ></video>
              <img
                v-else
                class="media-card__media"
                :src="artifactUrl(job)"
                :alt="imageAlt(job)"
                loading="lazy"
                decoding="async"
              />
            </div>
            <div class="media-card__body">
              <component
                :is="headingTag"
                :id="`media-card-${job.id}-title`"
                class="media-card__title"
              >
                {{ cardTitle(job) }}
              </component>
              <p v-if="promptForJob(job)" class="media-card__prompt">{{ promptForJob(job) }}</p>
              <p v-if="badges(job).length" class="media-card__badges" aria-label="Output details">
                <template v-for="(badge, index) in badges(job)" :key="badge.key">
                  <span class="media-card__badge">{{ badge.label }}</span>
                  <span
                    v-if="index < badges(job).length - 1"
                    class="media-card__dot"
                    aria-hidden="true"
                  >
                    ·
                  </span>
                </template>
              </p>
              <div class="media-card__actions">
                <a
                  class="p-button p-button-sm p-button-secondary p-button-outlined media-card__download"
                  :href="artifactUrl(job)"
                  :download="downloadName(job)"
                  :aria-label="`Download ${downloadName(job)}`"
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
                  :aria-label="`Reuse Params from ${cardTitle(job)} (job ${shortId(job)})`"
                  :disabled="isDeleting(job)"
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
                  :aria-label="`Delete ${cardTitle(job)} (job ${shortId(job)})`"
                  :loading="isDeleting(job)"
                  :disabled="isDeleting(job)"
                  data-testid="gallery-delete"
                  @click="$emit('delete', job)"
                />
              </div>
            </div>
          </article>
        </li>
      </ul>

      <div v-if="hasMore" class="media-gallery__more">
        <Button
          label="Load more"
          icon="pi pi-angle-down"
          size="small"
          severity="secondary"
          outlined
          type="button"
          :loading="loadingMore"
          :disabled="loadingMore"
          data-testid="gallery-load-more"
          @click="$emit('load-more')"
        />
        <span class="page-form__hint"
          >Showing {{ jobs.length }} of {{ total }} completed jobs.</span
        >
      </div>
    </template>
  </component>
</template>

<script setup>
import { computed } from 'vue'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import EmptyState from '@/components/common/EmptyState.vue'
import LoadingState from '@/components/common/LoadingState.vue'
import PageSection from '@/components/common/PageSection.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import {
  artifactUrlForJob,
  downloadFilenameForJob,
  findPresetForJob,
  mediaBadgesForJob,
  mediaKindForJob,
  mediaKindLabel,
  promptForJob,
} from './mediaFormat'

const props = defineProps({
  jobs: { type: Array, default: () => [] },
  presets: { type: Array, default: () => [] },
  gpuProfiles: { type: Array, default: () => [] },
  total: { type: Number, default: 0 },
  loading: { type: Boolean, default: false },
  loadingMore: { type: Boolean, default: false },
  error: { type: String, default: '' },
  deletingJobId: { type: String, default: '' },
  actionError: { type: String, default: '' },
  /** Render only the cards, banners and states (no outer PageSection header). */
  bare: { type: Boolean, default: false },
  /** Heading level for card titles and the per-gallery empty state. */
  headingTag: {
    type: String,
    default: 'h3',
    validator: (value) => /^h[1-6]$/.test(value),
  },
  emptyTitle: { type: String, default: 'No finished media yet' },
  emptyDescription: {
    type: String,
    default:
      'Completed images and videos appear here with their settings, download links, and reuse controls.',
  },
})

defineEmits(['refresh', 'load-more', 'reuse', 'delete', 'dismiss-error'])

const hasMore = computed(() => props.jobs.length < props.total)

const rootProps = computed(() =>
  props.bare
    ? { class: 'media-gallery media-gallery--bare', 'data-testid': 'media-gallery' }
    : {
        title: 'Gallery',
        description:
          "Completed images and videos. Download an artifact, reuse a job's settings, or delete old runs.",
        'data-testid': 'media-gallery',
      },
)

function presetFor(job) {
  return findPresetForJob(props.presets, job)
}

function isVideo(job) {
  return mediaKindForJob(job, presetFor(job)) === 'video'
}

function artifactUrl(job) {
  return artifactUrlForJob(job)
}

function kindLabel(job) {
  return mediaKindLabel(presetFor(job), job)
}

function cardTitle(job) {
  return String(presetFor(job)?.label || '').trim() || kindLabel(job) || 'Completed media'
}

function shortId(job) {
  return String(job?.id || '').slice(0, 8)
}

function imageAlt(job) {
  const prompt = promptForJob(job).trim()
  const kind = kindLabel(job).toLowerCase() || 'media'
  return prompt ? `Generated ${kind}: ${prompt}` : `Generated ${kind}`
}

function badges(job) {
  return mediaBadgesForJob(job, {
    preset: presetFor(job),
    gpuProfiles: props.gpuProfiles,
  })
}

function downloadName(job) {
  return downloadFilenameForJob(job, presetFor(job))
}

function isDeleting(job) {
  return props.deletingJobId === job.id
}
</script>

<style scoped>
.media-gallery--bare {
  display: flex;
  flex-direction: column;
  gap: var(--section-gap, 0.75rem);
  min-width: 0;
}

.media-gallery__grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 16rem), 1fr));
  gap: 0.75rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.media-gallery__item {
  display: flex;
  min-width: 0;
}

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

.media-gallery__more {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}

@media (max-width: 480px) {
  .media-card__actions .p-button,
  .media-card__download {
    flex-basis: 100%;
  }
}
</style>
