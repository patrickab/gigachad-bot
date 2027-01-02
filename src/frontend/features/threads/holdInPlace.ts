// Keeps a transcript row at its place on screen while it opens or closes.

const HOLD_MS = 600

/**
 * Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
 * frame until the layout settles; a wheel, touch or key of the reader ends it.
 */
export function holdInPlace(element: HTMLElement) {
  let root: HTMLElement | null = element.parentElement
  while (root && !/(auto|scroll)/.test(getComputedStyle(root).overflowY)) root = root.parentElement
  if (!root || typeof requestAnimationFrame === "undefined") return
  const scroller = root
  const top = element.getBoundingClientRect().top
  const end = performance.now() + HOLD_MS
  let stopped = false
  const stop = () => { stopped = true }
  const events = ["wheel", "touchstart", "keydown"] as const
  for (const name of events) scroller.addEventListener(name, stop, { passive: true, once: true })
  const step = () => {
    const shift = element.getBoundingClientRect().top - top
    if (!stopped && shift !== 0) scroller.scrollTop += shift
    if (!stopped && performance.now() < end) requestAnimationFrame(step)
    else for (const name of events) scroller.removeEventListener(name, stop)
  }
  requestAnimationFrame(step)
}
