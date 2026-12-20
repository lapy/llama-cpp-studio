/** Apply a bulk start/stop transition to the view's per-row busy markers. */
export function applyBulkTransition({ id, action, active }, markers, keyOf) {
  const target = action === 'start' ? markers.starting : markers.stopping
  const key = keyOf(id)
  if (active) target.value.add(key)
  else target.value.delete(key)
  target.value = new Set(target.value)
}

/** Clear a successful bulk selection and let the catalog poll reflect results. */
export function finishBulk(result, clearSelection, queueCatalogPoll) {
  if (result?.done) clearSelection()
  queueCatalogPoll()
}

/** Report only verified stop outcomes; a timeout is not a completed stop. */
export function reportStopOutcome(toast, confirmed) {
  if (confirmed) {
    toast.add({ severity: 'success', summary: 'Model stopped', life: 3000 })
    return
  }
  toast.add({
    severity: 'warn',
    summary: 'Stop not confirmed',
    detail: 'The model was not observed stopped. Refresh finished; you can stop it again.',
    life: 7000,
  })
}
