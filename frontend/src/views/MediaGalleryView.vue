<template>
  <div class="media-gallery-view" data-testid="media-gallery-view">
    <PageSection
      title="Gallery"
      description="Every completed output in one place. Play or download audio, browse images and video, or reuse a visual job's settings."
    >
      <template #meta>
        <Tag
          v-if="totalCount"
          :value="`${totalCount} completed`"
          severity="secondary"
          data-testid="gallery-total"
        />
      </template>
      <template #actions>
        <Button
          label="Refresh gallery"
          icon="pi pi-refresh"
          size="small"
          severity="secondary"
          outlined
          type="button"
          :loading="refreshing"
          :disabled="refreshing"
          data-testid="gallery-refresh"
          @click="refresh"
        />
      </template>

      <StateBanner v-if="mediaStore.jobsError" severity="error" data-testid="gallery-visual-error">
        {{ mediaStore.jobsError }}
        <template #actions>
          <Button
            label="Retry visual jobs"
            icon="pi pi-refresh"
            size="small"
            type="button"
            :loading="mediaStore.jobsLoading"
            @click="mediaStore.loadCompletedJobs()"
          />
        </template>
      </StateBanner>
      <StateBanner v-if="audioGallery.error" severity="error" data-testid="gallery-audio-error">
        {{ audioGallery.error }}
        <template #actions>
          <Button
            label="Retry audio results"
            icon="pi pi-refresh"
            size="small"
            type="button"
            :loading="audioGallery.loading"
            @click="audioGallery.fetch()"
          />
        </template>
      </StateBanner>
      <StateBanner
        v-if="mediaStore.deleteError"
        severity="error"
        data-testid="gallery-visual-action-error"
      >
        {{ mediaStore.deleteError }}
        <template #actions>
          <Button
            label="Dismiss"
            size="small"
            text
            type="button"
            @click="mediaStore.clearDeleteError()"
          />
        </template>
      </StateBanner>
      <StateBanner
        v-if="audioGallery.deleteError"
        severity="error"
        data-testid="gallery-audio-action-error"
      >
        {{ audioGallery.deleteError }}
        <template #actions>
          <Button
            label="Dismiss"
            size="small"
            text
            type="button"
            @click="audioGallery.clearDeleteError()"
          />
        </template>
      </StateBanner>

      <div class="gallery-results" data-testid="gallery-results">
        <LoadingState
          v-if="globalLoading"
          message="Loading completed media…"
          data-testid="gallery-loading"
        />
        <EmptyState
          v-else-if="globalEmpty"
          icon="pi pi-images"
          heading-tag="h3"
          title="No completed media yet"
          description="Run an audio task or start a visual job; completed outputs will appear here in Gallery."
          data-testid="gallery-empty"
        />
        <template v-else>
          <ul
            v-if="unifiedEntries.length"
            class="gallery-unified__grid"
            aria-label="Completed media"
            data-testid="gallery-unified-grid"
          >
            <li
              v-for="entry in unifiedEntries"
              :key="entry.key"
              class="gallery-unified__item"
              :data-gallery-kind="entry.type"
              :data-entry-key="entry.key"
            >
              <AudioGalleryCard
                v-if="entry.type === 'audio'"
                heading-tag="h3"
                :item="entry.item"
                :deleting="audioGallery.deletingId === entry.item.id"
                @delete="confirmDeleteAudio"
                @open="$emit('open-audio', $event)"
              />
              <MediaGalleryCard
                v-else
                heading-tag="h3"
                :job="entry.item"
                :preset="entry.preset"
                :gpu-profiles="mediaStore.gpuProfiles"
                :deleting="mediaStore.deletingJobId === entry.item.id"
                @reuse="$emit('reuse', $event)"
                @delete="confirmDeleteVisual"
              />
            </li>
          </ul>

          <LoadingState
            v-if="
              (visualInitialLoading && !visualJobs.length) ||
              (audioInitialLoading && !audioItems.length)
            "
            inline
            small
            message="Loading more media…"
            data-testid="gallery-more-loading"
          />

          <div v-if="visualHasMore || audioHasMore" class="gallery-more">
            <Button
              v-if="visualHasMore"
              label="Load more images & video"
              icon="pi pi-angle-down"
              size="small"
              severity="secondary"
              outlined
              type="button"
              :loading="mediaStore.jobsLoadingMore"
              :disabled="mediaStore.jobsLoadingMore"
              data-testid="gallery-load-more"
              @click="mediaStore.loadMoreJobs()"
            />
            <Button
              v-if="audioHasMore"
              label="Load more audio"
              icon="pi pi-angle-down"
              size="small"
              severity="secondary"
              outlined
              type="button"
              :loading="audioGallery.loadingMore"
              :disabled="audioGallery.loadingMore"
              data-testid="gallery-audio-load-more"
              @click="audioGallery.loadMore()"
            />
            <span class="page-form__hint">
              Showing {{ unifiedEntries.length }} of {{ totalCount }} completed outputs.
            </span>
          </div>
        </template>
      </div>
    </PageSection>
  </div>
</template>

<script setup>
import { computed, onMounted } from 'vue'
import { useConfirm } from 'primevue/useconfirm'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import EmptyState from '@/components/common/EmptyState.vue'
import LoadingState from '@/components/common/LoadingState.vue'
import PageSection from '@/components/common/PageSection.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import AudioGalleryCard from '@/components/media/AudioGalleryCard.vue'
import MediaGalleryCard from '@/components/media/MediaGalleryCard.vue'
import {
  confirmDeleteAudioResult,
  confirmDeleteMediaJob,
} from '@/components/media/mediaGalleryActions'
import { findPresetForJob } from '@/components/media/mediaFormat'
import { useAudioGalleryStore } from '@/stores/audioGallery'
import { useMediaStore } from '@/stores/media'

defineEmits(['reuse', 'open-audio'])

const mediaStore = useMediaStore()
const audioGallery = useAudioGalleryStore()
const toast = useToast()
const confirm = useConfirm()

const visualJobs = computed(() => mediaStore.jobs || [])
const audioItems = computed(() => audioGallery.items || [])

const totalCount = computed(() => (audioGallery.total || 0) + (mediaStore.jobsTotal || 0))
const bothEmpty = computed(() => !visualJobs.value.length && !audioItems.value.length)
const visualInitialLoading = computed(
  () => mediaStore.jobsLoading || (!mediaStore.jobsLoaded && !mediaStore.jobsError),
)
const audioInitialLoading = computed(
  () => audioGallery.loading || (!audioGallery.loaded && !audioGallery.error),
)
const hasLoadErrors = computed(() => Boolean(mediaStore.jobsError || audioGallery.error))
const globalLoading = computed(
  () =>
    bothEmpty.value &&
    !hasLoadErrors.value &&
    (visualInitialLoading.value || audioInitialLoading.value),
)
const globalEmpty = computed(() => bothEmpty.value && !globalLoading.value && !hasLoadErrors.value)
const refreshing = computed(() => mediaStore.jobsLoading || audioGallery.loading)
const visualHasMore = computed(() => visualJobs.value.length < (mediaStore.jobsTotal || 0))
const audioHasMore = computed(() => audioItems.value.length < (audioGallery.total || 0))

function createdTime(value) {
  const stamp = Date.parse(String(value || ''))
  return Number.isFinite(stamp) ? stamp : 0
}

/** One mixed, newest-first stream: audio clips and visual jobs share one grid. */
const unifiedEntries = computed(() => {
  const entries = []
  for (const item of audioItems.value) {
    entries.push({
      key: `audio:${item.id}`,
      type: 'audio',
      item,
      created_at: item.created_at,
    })
  }
  for (const job of visualJobs.value) {
    entries.push({
      key: `visual:${job.id}`,
      type: 'visual',
      item: job,
      preset: findPresetForJob(mediaStore.presets, job),
      created_at: job.created_at,
    })
  }
  return entries.sort((left, right) => createdTime(right.created_at) - createdTime(left.created_at))
})

async function refresh() {
  if (!mediaStore.presetsLoaded && !mediaStore.presetsLoading) mediaStore.loadPresets()
  await Promise.allSettled([mediaStore.loadCompletedJobs(), audioGallery.fetch()])
}

function confirmDeleteVisual(job) {
  confirmDeleteMediaJob(job, { confirm, toast, mediaStore })
}

function confirmDeleteAudio(item) {
  confirmDeleteAudioResult(item, { confirm, toast, audioGallery })
}

onMounted(refresh)
</script>

<style scoped>
.media-gallery-view {
  min-width: 0;
}

.gallery-results {
  display: flex;
  flex-direction: column;
  gap: var(--section-gap, 1rem);
  min-width: 0;
}

.gallery-unified__grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 16rem), 1fr));
  gap: 0.75rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.gallery-unified__item {
  display: flex;
  min-width: 0;
}

.gallery-more {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
}
</style>
