/**
 * Tap-to-reveal bridge for PrimeVue's hover/focus tooltip directive.
 *
 * Touch screens emit no mouseenter, and a plain click hides the PrimeVue
 * tooltip. The first tap on an informational trigger pins it; the next tap on
 * the same trigger dismisses it. An actionable control (enabled button, link,
 * summary, form control) is never intercepted: its first tap activates it.
 * Tapping elsewhere (or Escape) dismisses a pinned tooltip. Mouse and keyboard
 * behavior is left untouched.
 */
export function installTouchTooltips() {
  if (typeof document === 'undefined') return () => {}

  const ACTIONABLE_SELECTOR = [
    'a[href]:not([aria-disabled="true"])',
    'button:not([disabled]):not([aria-disabled="true"])',
    'summary',
    'label',
    'input:not([disabled])',
    'select:not([disabled])',
    'textarea:not([disabled])',
    '[contenteditable="true"]',
    '[role="button"]:not([aria-disabled="true"])',
    '[role="link"]:not([aria-disabled="true"])',
    '[role="checkbox"]:not([aria-disabled="true"])',
    '[role="radio"]:not([aria-disabled="true"])',
    '[role="switch"]:not([aria-disabled="true"])',
    '[role="tab"]:not([aria-disabled="true"])',
    '[role="menuitem"]:not([aria-disabled="true"])',
  ].join(', ')

  let activeTrigger = null
  let suppressClick = null
  let hidingPinnedTooltip = false

  function isTooltipOpen(element) {
    const id = element.getAttribute('aria-describedby')
    return Boolean(id && document.getElementById(id)?.getAttribute('role') === 'tooltip')
  }

  function hide(element = activeTrigger) {
    if (!element) return
    // PrimeVue's hide path listens for this event, so bypass only our own
    // dismissal gate below and let the directive remove its DOM tooltip.
    hidingPinnedTooltip = true
    element.dispatchEvent(new window.MouseEvent('mouseleave'))
    hidingPinnedTooltip = false
    if (activeTrigger === element) activeTrigger = null
  }

  function triggerFor(target) {
    return target instanceof window.Element ? target.closest('[data-pd-tooltip]') : null
  }

  function actionableInside(target, trigger) {
    if (!(target instanceof window.Element)) return false
    const control = target.closest(ACTIONABLE_SELECTOR)
    return Boolean(control && trigger.contains(control))
  }

  function onPointerDown(event) {
    if (event.pointerType !== 'touch' && event.pointerType !== 'pen') return
    // A cancelled first-tap gesture may not emit a click at all. Always start
    // each new gesture with a clean suppression slot.
    suppressClick = null
    const trigger = triggerFor(event.target)
    if (!trigger) {
      hide()
      return
    }
    if (actionableInside(event.target, trigger)) {
      // A control's first tap must perform its action. Suppressing pointerdown
      // here leaves a textarea focused and the virtual keyboard open, so the
      // browser scrolls back to it instead of running the tap's action.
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
    // Touch pointers still synthesize compatibility click events unless the
    // pointer stream is cancelled. Cancelling pointerdown makes the pin
    // deterministic; the next tap takes the open-trigger branch and is not
    // cancelled, so it activates the control normally.
    event.preventDefault()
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

  function onMouseLeave(event) {
    // After a touch tap Chromium/Firefox may synthesize compatibility mouse
    // events, including mouseleave bubbles across the whole hover chain.
    // Those must not dismiss a tooltip that was deliberately pinned by tap.
    if (activeTrigger && !hidingPinnedTooltip) {
      event.stopImmediatePropagation()
      event.stopPropagation()
    }
  }

  function onScroll() {
    if (activeTrigger) hide(activeTrigger)
  }

  document.addEventListener('pointerdown', onPointerDown, { capture: true, passive: false })
  document.addEventListener('click', onClick, true)
  document.addEventListener('keydown', onKeydown, true)
  document.addEventListener('mouseleave', onMouseLeave, true)
  window.addEventListener('scroll', onScroll, true)

  return () => {
    document.removeEventListener('pointerdown', onPointerDown, { capture: true, passive: false })
    document.removeEventListener('click', onClick, true)
    document.removeEventListener('keydown', onKeydown, true)
    document.removeEventListener('mouseleave', onMouseLeave, true)
    window.removeEventListener('scroll', onScroll, true)
    suppressClick = null
    hide()
  }
}
