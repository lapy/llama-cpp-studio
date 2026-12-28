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
          <MediaGalleryCard
            :job="job"
            :preset="presetFor(job)"
            :gpu-profiles="gpuProfiles"
            :heading-tag="headingTag"
            :deleting="isDeleting(job)"
            @reuse="$emit('reuse', $event)"
            @delete="$emit('delete', $event)"
          />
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
import MediaGalleryCard from './MediaGalleryCard.vue'
import { findPresetForJob } from './mediaFormat'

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

.media-gallery__more {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
</style>
