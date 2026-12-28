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

      <SectionTabs
        :model-value="filter"
        :items="filterItems"
        id-prefix="gallery-filter"
        single-panel
        variant="pills"
        aria-label="Gallery media types"
        @update:model-value="filter = $event"
      />

      <StateBanner
        v-if="showVisualSection && mediaStore.jobsError"
        severity="error"
        data-testid="gallery-visual-error"
      >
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
      <StateBanner
        v-if="showAudioSection && audioGallery.error"
        severity="error"
        data-testid="gallery-audio-error"
      >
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
        v-if="showVisualSection && mediaStore.deleteError"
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
        v-if="showAudioSection && audioGallery.deleteError"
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

      <div
        :id="`gallery-filter-panel-${filter}`"
        role="tabpanel"
        :aria-labelledby="`gallery-filter-tab-${filter}`"
        tabindex="0"
        class="gallery-results"
      >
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
          <section
            v-if="showAudioSection && (audioItems.length || !audioGallery.error)"
            class="gallery-section"
            aria-labelledby="gallery-audio-heading"
            data-testid="gallery-audio-section"
          >
            <header class="gallery-section__header">
              <div class="gallery-section__heading">
                <h3 id="gallery-audio-heading" class="gallery-section__title">Audio</h3>
                <p class="gallery-section__description">
                  Saved audio results with playback, download, and removal controls.
                </p>
              </div>
              <Tag
                v-if="audioGallery.total"
                :value="countLabel(audioGallery.total, 'audio result')"
                severity="secondary"
              />
            </header>

            <LoadingState
              v-if="audioGallery.loading && !audioItems.length"
              inline
              small
              message="Loading audio results…"
              data-testid="gallery-audio-loading"
            />
            <EmptyState
              v-else-if="!audioItems.length && !audioGallery.error"
              icon="pi pi-volume-up"
              heading-tag="h4"
              title="No audio results yet"
              description="Run a task in Audio; completed clips are saved here automatically."
            />
            <template v-else-if="audioItems.length">
              <ul class="gallery-audio__grid" aria-label="Completed audio results">
                <li v-for="item in audioItems" :key="item.id" class="gallery-audio__item">
                  <AudioGalleryCard
                    :item="item"
                    :deleting="audioGallery.deletingId === item.id"
                    @delete="confirmDeleteAudio"
                    @open="$emit('open-audio', $event)"
                  />
                </li>
              </ul>
              <div v-if="audioHasMore" class="gallery-more">
                <Button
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
                <span class="page-form__hint"
                  >Showing {{ audioItems.length }} of {{ audioGallery.total }} audio results.</span
                >
              </div>
            </template>
          </section>

          <section
            v-if="showVisualSection && (visualJobs.length || !mediaStore.jobsError)"
            class="gallery-section"
            aria-labelledby="gallery-visual-heading"
            data-testid="gallery-visual-section"
          >
            <header class="gallery-section__header">
              <div class="gallery-section__heading">
                <h3 id="gallery-visual-heading" class="gallery-section__title">
                  Images &amp; video
                </h3>
                <p class="gallery-section__description">
                  Completed visual jobs with downloads, settings reuse, and removal controls.
                </p>
              </div>
              <Tag
                v-if="mediaStore.jobsTotal"
                :value="countLabel(mediaStore.jobsTotal, 'visual job')"
                severity="secondary"
              />
            </header>

            <MediaGallery
              bare
              heading-tag="h4"
              empty-title="No images or video yet"
              empty-description="Completed image and video jobs appear here with downloads and Reuse Params."
              :jobs="visualJobs"
              :presets="mediaStore.presets"
              :gpu-profiles="mediaStore.gpuProfiles"
              :total="mediaStore.jobsTotal"
              :loading="visualLoading"
              :loading-more="mediaStore.jobsLoadingMore"
              :error="mediaStore.jobsError"
              :deleting-job-id="mediaStore.deletingJobId"
              :action-error="mediaStore.deleteError"
              @load-more="mediaStore.loadMoreJobs()"
              @reuse="$emit('reuse', $event)"
              @delete="confirmDeleteVisual"
              @dismiss-error="mediaStore.clearDeleteError()"
            />
          </section>
        </template>
      </div>
    </PageSection>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { useConfirm } from 'primevue/useconfirm'
import { useToast } from 'primevue/usetoast'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import EmptyState from '@/components/common/EmptyState.vue'
import LoadingState from '@/components/common/LoadingState.vue'
import PageSection from '@/components/common/PageSection.vue'
import SectionTabs from '@/components/common/SectionTabs.vue'
import StateBanner from '@/components/common/StateBanner.vue'
import AudioGalleryCard from '@/components/media/AudioGalleryCard.vue'
import MediaGallery from '@/components/media/MediaGallery.vue'
import {
  confirmDeleteAudioResult,
  confirmDeleteMediaJob,
} from '@/components/media/mediaGalleryActions'
import { useAudioGalleryStore } from '@/stores/audioGallery'
import { useMediaStore } from '@/stores/media'

defineEmits(['reuse', 'open-audio'])

const mediaStore = useMediaStore()
const audioGallery = useAudioGalleryStore()
const toast = useToast()
const confirm = useConfirm()

const filter = ref('all')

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
const visualLoading = computed(
  () => mediaStore.jobsLoading || (!mediaStore.jobsLoaded && !mediaStore.jobsError),
)
const audioHasMore = computed(() => audioItems.value.length < audioGallery.total)

const showAudioSection = computed(() => filter.value !== 'visual')
const showVisualSection = computed(() => filter.value !== 'audio')

const filterItems = computed(() => [
  { id: 'all', label: 'All', count: totalCount.value || 0 },
  { id: 'audio', label: 'Audio', count: audioGallery.total || 0 },
  { id: 'visual', label: 'Images & video', count: mediaStore.jobsTotal || 0 },
])

function countLabel(count, noun) {
  return `${count} ${noun}${count === 1 ? '' : 's'}`
}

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

.gallery-results:focus-visible {
  border-radius: var(--radius-md);
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
}

.gallery-section {
  display: flex;
  flex-direction: column;
  gap: var(--section-gap, 0.75rem);
  min-width: 0;
  padding-top: 0.25rem;
}

.gallery-section + .gallery-section {
  padding-top: 1rem;
  border-top: 1px solid var(--border-primary);
}

.gallery-section__header {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.5rem 1rem;
}

.gallery-section__heading {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  min-width: 0;
}

.gallery-section__title {
  margin: 0;
  color: var(--text-primary);
  font-size: var(--text-lg);
  font-weight: 650;
  line-height: 1.3;
}

.gallery-section__description {
  margin: 0;
  color: var(--text-secondary);
  font-size: var(--text-sm);
  line-height: 1.5;
}

.gallery-audio__grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 17rem), 1fr));
  gap: 0.75rem;
  margin: 0;
  padding: 0;
  list-style: none;
}

.gallery-audio__item {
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
