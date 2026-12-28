<template>
  <div class="media-hub page-shell page-shell--relaxed page-shell--wide">
    <PageHeader
      title="Media"
      description="Generate audio, images, and video in one place. Completed outputs live in Gallery."
    >
      <template #meta>
        <Tag
          v-if="audioCount"
          :value="audioCountLabel"
          severity="secondary"
          data-testid="hub-audio-count"
        />
        <Tag
          v-if="visualCount"
          :value="visualCountLabel"
          severity="secondary"
          data-testid="hub-visual-count"
        />
      </template>
    </PageHeader>

    <SectionTabs
      :model-value="activeView"
      :items="viewTabs"
      id-prefix="media-hub"
      single-panel
      aria-label="Media sections"
      @update:model-value="selectView"
    />

    <div
      :id="`media-hub-panel-${activeView}`"
      role="tabpanel"
      :aria-labelledby="`media-hub-tab-${activeView}`"
      tabindex="0"
      class="media-hub__panel"
    >
      <AudioWorkspace v-if="activeView === 'audio'" embedded @result="persistAudioResult" />
      <MediaWorkspace
        v-else-if="activeView === 'generate'"
        embedded
        :show-gallery="false"
        :pending-reuse="pendingReuseJob"
        @reuse-consumed="onReuseConsumed"
      />
      <MediaGalleryView v-else @reuse="reuseFromGallery" @open-audio="openAudioFromGallery" />
    </div>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useToast } from 'primevue/usetoast'
import Tag from 'primevue/tag'
import PageHeader from '@/components/common/PageHeader.vue'
import SectionTabs from '@/components/common/SectionTabs.vue'
import { useAudioGalleryStore } from '@/stores/audioGallery'
import { mediaErrorMessage, useMediaStore } from '@/stores/media'
import AudioWorkspace from '@/views/AudioWorkspace.vue'
import MediaGalleryView from '@/views/MediaGalleryView.vue'
import MediaWorkspace from '@/views/MediaWorkspace.vue'

const VIEWS = ['audio', 'generate', 'gallery']
const DEFAULT_VIEW = 'generate'

const viewTabs = [
  { id: 'audio', label: 'Audio', icon: 'pi pi-volume-up' },
  { id: 'generate', label: 'Generate', icon: 'pi pi-sparkles' },
  { id: 'gallery', label: 'Gallery', icon: 'pi pi-images' },
]

const route = useRoute()
const router = useRouter()
const toast = useToast()
const mediaStore = useMediaStore()
const audioGallery = useAudioGalleryStore()

const pendingReuseJob = ref(null)
const savedResults = new WeakSet()

function normalizeView(value) {
  const raw = Array.isArray(value) ? value[0] : value
  const view = String(raw ?? '')
    .trim()
    .toLowerCase()
  return VIEWS.includes(view) ? view : DEFAULT_VIEW
}

const activeView = computed(() => normalizeView(route.query?.view))

const audioCount = computed(() => audioGallery.total || 0)
const visualCount = computed(() => mediaStore.jobsTotal || 0)
const audioCountLabel = computed(
  () => `${audioCount.value} audio result${audioCount.value === 1 ? '' : 's'}`,
)
const visualCountLabel = computed(
  () => `${visualCount.value} visual job${visualCount.value === 1 ? '' : 's'}`,
)

function selectView(view) {
  const next = normalizeView(view)
  if (next === activeView.value) return
  router.replace({ query: { ...(route.query || {}), view: next } })
}

function reuseFromGallery(job) {
  if (!job) return
  pendingReuseJob.value = job
  selectView('generate')
}

function onReuseConsumed(job) {
  if (!job || pendingReuseJob.value === job) pendingReuseJob.value = null
}

function openAudioFromGallery(item) {
  const query = { ...(route.query || {}), view: 'audio' }
  const modelId = typeof item?.model_id === 'string' ? item.model_id.trim() : ''
  const task = typeof item?.task === 'string' ? item.task.trim() : ''
  if (modelId) query.model = modelId
  else delete query.model
  if (task) query.tab = task
  else delete query.tab
  router.replace({ query })
}

/**
 * Persist audio task outputs in the background. The Audio result panel has
 * already been published; upload failures only raise a non-blocking warning
 * and never block the next task.
 */
async function persistAudioResult(result) {
  if (!result || typeof result !== 'object' || savedResults.has(result)) return
  savedResults.add(result)
  const clips = (Array.isArray(result.clips) ? result.clips : []).filter(
    (clip) => clip && clip.blob instanceof Blob,
  )
  if (!clips.length) return
  const context = {
    model_id: result.model_id || null,
    model_label: result.model_label || null,
    task: result.task || null,
    task_label: result.task_label || null,
    input:
      result.input && typeof result.input === 'object' && !Array.isArray(result.input)
        ? result.input
        : null,
  }
  const outcomes = await Promise.allSettled(
    clips.map((clip) =>
      audioGallery.saveResult({
        ...context,
        blob: clip.blob,
        filename: clip.filename || 'audio.wav',
        label: clip.label || context.task_label || context.task || null,
        sample_rate: clip.sample_rate ?? null,
        channels: clip.channels ?? null,
      }),
    ),
  )
  const failures = outcomes.filter((outcome) => outcome.status === 'rejected')
  if (failures.length) {
    const detail = mediaErrorMessage(
      failures[0].reason,
      'Playback and download remain available in the result panel.',
    )
    toast.add({
      severity: 'warn',
      summary: 'Audio result not saved to Gallery',
      detail:
        failures.length > 1
          ? `${failures.length} of ${clips.length} clips were not saved. ${detail}`
          : detail,
      life: 6000,
    })
    return
  }
  toast.add({
    severity: 'success',
    summary: 'Audio result saved to Gallery',
    detail:
      clips.length > 1
        ? `${clips.length} clips are available in Gallery.`
        : 'Playback and download are available in Gallery.',
    life: 3000,
  })
}
</script>

<style scoped>
.media-hub__panel {
  min-width: 0;
}

.media-hub__panel:focus-visible {
  border-radius: var(--radius-lg);
  outline: 2px solid var(--accent-primary);
  outline-offset: 2px;
}
</style>
