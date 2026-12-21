<template>
  <div
    class="audio-result-region"
    role="status"
    aria-live="polite"
    :aria-busy="loading ? 'true' : 'false'"
  >
    <PageSection v-if="hasContent" :title="title">
      <StateBanner v-if="error" severity="error" icon="">{{ error }}</StateBanner>
      <div v-for="clip in clips" :key="clip.id" class="task-audio-clip">
        <div v-if="clip.label && clips.length > 1" class="page-subheading">{{ clip.label }}</div>
        <audio :src="clip.url" controls class="audio-player" />
        <div class="clip-actions">
          <Button
            :label="downloadLabel(clip)"
            icon="pi pi-download"
            size="small"
            severity="secondary"
            outlined
            @click="$emit('download', clip)"
          />
        </div>
      </div>
      <pre
        v-if="text"
        class="audio-transcript"
        tabindex="0"
        aria-label="Audio text result"
        v-text="text"
      />
    </PageSection>
    <PageSection v-else-if="loading" class="audio-result-pending" :title="title">
      <LoadingState inline small message="Generating task output…" />
    </PageSection>
    <PageSection v-else-if="placeholder" class="audio-result-placeholder" :title="title">
      <div class="audio-result-placeholder__body">
        <span class="audio-result-placeholder__icon" aria-hidden="true">
          <i class="pi pi-volume-up" />
        </span>
        <p>{{ placeholder }}</p>
      </div>
    </PageSection>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import Button from 'primevue/button'
import LoadingState from '@/components/common/LoadingState.vue'
import PageSection from '@/components/common/PageSection.vue'
import StateBanner from '@/components/common/StateBanner.vue'

const props = defineProps({
  title: { type: String, default: 'Result' },
  error: { type: String, default: '' },
  clips: { type: Array, default: () => [] },
  text: { type: String, default: '' },
  loading: { type: Boolean, default: false },
  placeholder: { type: String, default: '' },
})

defineEmits(['download'])

const hasContent = computed(() => Boolean(props.error || props.clips?.length || props.text))

function downloadLabel(clip) {
  if (props.clips.length > 1 && clip?.label) {
    return `Download ${clip.label}`
  }
  return 'Download WAV'
}
</script>

<style scoped>
.clip-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  margin-top: 0.5rem;
}

.audio-player {
  display: block;
  width: 100%;
}

.audio-transcript {
  max-height: 20rem;
  margin: 0.75rem 0 0;
  padding: 0.75rem;
  overflow: auto;
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  background: color-mix(in srgb, var(--bg-surface) 65%, transparent);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: var(--text-sm);
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
}

.task-audio-clip + .task-audio-clip {
  margin-top: 1rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--border-primary);
}

.task-audio-clip:first-of-type {
  margin-top: 0.35rem;
}

.audio-result-placeholder__body {
  display: flex;
  align-items: flex-start;
  gap: 0.75rem;
  color: var(--text-secondary);
  font-size: var(--text-sm);
  line-height: 1.55;
}

.audio-result-placeholder__body p {
  margin: 0;
}

.audio-result-placeholder__icon {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  width: 2rem;
  height: 2rem;
  border-radius: 999px;
  background: var(--accent-cyan-soft);
  color: var(--accent-primary);
}

@media (max-width: 899px) {
  .audio-result-placeholder {
    display: none;
  }
}
</style>
