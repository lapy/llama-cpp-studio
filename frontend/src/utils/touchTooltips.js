/**
 * Tap-to-reveal bridge for PrimeVue's hover/focus tooltip directive.
 *
 * Touch screens emit no mouseenter, and a plain click hides the PrimeVue
 * tooltip. The first tap on any `v-tooltip` trigger therefore pins it and
 * cancels only that tap's activating click; the next tap on the same trigger
 * dismisses the pin and lets the control act normally. Tapping elsewhere (or
 * Escape) dismisses it. Mouse and keyboard behavior is left untouched.
 */
export function installTouchTooltips() {
  if (typeof document === 'undefined') return () => {}

  let activeTrigger = null
  let suppressClick = null

  function isTooltipOpen(element) {
    const id = element.getAttribute('aria-describedby')
    return Boolean(id && document.getElementById(id)?.getAttribute('role') === 'tooltip')
  }

  function hide(element = activeTrigger) {
    if (!element) return
    element.dispatchEvent(new window.MouseEvent('mouseleave'))
    if (activeTrigger === element) activeTrigger = null
  }

  function triggerFor(target) {
    return target instanceof window.Element ? target.closest('[data-pd-tooltip]') : null
  }

  function onPointerDown(event) {
    if (event.pointerType !== 'touch' && event.pointerType !== 'pen') return
    const trigger = triggerFor(event.target)
    if (!trigger) {
      hide()
      return
    }
    if (activeTrigger === trigger && isTooltipOpen(trigger)) {
      hide(trigger)
      return
    }
    if (activeTrigger && activeTrigger !== trigger) hide(activeTrigger)
    trigger.dispatchEvent(new window.MouseEvent('mouseenter'))
    activeTrigger = trigger
    suppressClick = trigger
  }

  function onClick(event) {
    if (!suppressClick) return
    if (triggerFor(event.target) !== suppressClick) {
      suppressClick = null
      return
    }
    suppressClick = null
    event.preventDefault()
    event.stopPropagation()
  }

  function onKeydown(event) {
    if (event.key === 'Escape' || event.code === 'Escape') hide()
  }

  function onScroll() {
    if (activeTrigger) hide(activeTrigger)
  }

  document.addEventListener('pointerdown', onPointerDown, true)
  document.addEventListener('click', onClick, true)
  document.addEventListener('keydown', onKeydown, true)
  window.addEventListener('scroll', onScroll, true)

  return () => {
    document.removeEventListener('pointerdown', onPointerDown, true)
    document.removeEventListener('click', onClick, true)
    document.removeEventListener('keydown', onKeydown, true)
    window.removeEventListener('scroll', onScroll, true)
    suppressClick = null
    hide()
  }
}
