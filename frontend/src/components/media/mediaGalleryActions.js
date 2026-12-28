/**
 * Shared confirmation flows for deleting gallery items. Both the inline
 * visual gallery and the unified gallery use the same wording and store calls.
 */
import { requireSingleConfirmation } from '@/composables/singleConfirm'
import { audioResultTitle } from './audioGalleryFormat'

export function confirmDeleteMediaJob(job, { confirm, toast, mediaStore }) {
  if (!job?.id) return
  const label = `${mediaStore.jobKindLabel(job)} job ${String(job.id).slice(0, 8)}`
  requireSingleConfirmation(confirm, {
    header: 'Delete completed job',
    message: `Delete this ${label}? Its artifact and job records will be removed permanently.`,
    icon: 'pi pi-exclamation-triangle',
    acceptLabel: 'Delete job',
    rejectLabel: 'Keep job',
    accept: async () => {
      const deleted = await mediaStore.deleteJob(job.id)
      if (deleted) {
        toast.add({
          severity: 'success',
          summary: 'Completed job deleted',
          life: 3000,
        })
      } else {
        toast.add({
          severity: 'error',
          summary: 'Delete failed',
          detail: mediaStore.deleteError,
          life: 5000,
        })
      }
    },
    onHide: () => {},
  })
}

export function confirmDeleteAudioResult(item, { confirm, toast, audioGallery }) {
  if (!item?.id) return
  const title = audioResultTitle(item)
  requireSingleConfirmation(confirm, {
    header: 'Delete audio result',
    message: `Delete “${title}”? Its audio playback, download, and record will be removed permanently.`,
    icon: 'pi pi-exclamation-triangle',
    acceptLabel: 'Delete audio',
    rejectLabel: 'Keep audio',
    accept: async () => {
      const deleted = await audioGallery.remove(item.id)
      if (deleted) {
        toast.add({
          severity: 'success',
          summary: 'Audio result deleted',
          life: 3000,
        })
      } else {
        toast.add({
          severity: 'error',
          summary: 'Delete failed',
          detail: audioGallery.deleteError,
          life: 5000,
        })
      }
    },
    onHide: () => {},
  })
}
