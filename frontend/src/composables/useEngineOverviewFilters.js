import { ref } from 'vue'
import { useQueryState } from '@/composables/useQueryState'

/** URL-backed task/hardware filters for the Engines overview. */
export function useEngineOverviewFilters() {
  const task = ref('all')
  const hardware = ref('all')
  useQueryState({
    task: {
      get: () => task.value,
      set: (value) => {
        task.value = value
      },
      parse: (value) => (['text', 'embeddings', 'audio'].includes(value) ? value : 'all'),
      default: 'all',
    },
    hardware: {
      get: () => hardware.value,
      set: (value) => {
        hardware.value = value
      },
      parse: (value) => (['cpu', 'sm70'].includes(value) ? value : 'all'),
      default: 'all',
    },
  })
  function reset() {
    task.value = 'all'
    hardware.value = 'all'
  }
  return { task, hardware, reset }
}
