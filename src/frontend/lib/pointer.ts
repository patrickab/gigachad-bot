// Pointer drags: `trackPointer` follows the pointer on `window`, `capturePointerDrag` captures it on a drag handle.
// - Capture keeps a handle's drag alive while the pointer crosses an iframe, which would otherwise swallow the moves and the release

/** Events that end a captured drag; a release also loses the capture, so `onEnd` must run only once. */
const END_EVENTS = ["pointerup", "pointercancel", "lostpointercapture"] as const

/**
 * Captures the pointer on `handle` and reports its moves until release, cancel or lost capture, then runs `onEnd` once.
 *
 * - `pageCursor` shows that cursor on the whole page and locks text selection while dragging; without it the page stays untouched
 * - The returned function stops the drag early (e.g. on unmount) without calling `onEnd`
 */
export function capturePointerDrag(
  handle: HTMLElement,
  pointerId: number,
  { onMove, onEnd, pageCursor }: { onMove: (event: PointerEvent) => void; onEnd?: () => void; pageCursor?: string },
): () => void {
  let dragging = true
  const stop = () => {
    if (!dragging) return false
    dragging = false
    handle.removeEventListener("pointermove", onMove)
    for (const type of END_EVENTS) handle.removeEventListener(type, finish)
    if (pageCursor) {
      document.body.style.cursor = ""
      document.body.style.userSelect = ""
    }
    return true
  }
  const finish = (event: Event) => {
    // Bubbled up from an element inside that lost the capture to `handle`
    if (event.type === "lostpointercapture" && event.target !== handle) return
    if (stop()) onEnd?.()
  }
  handle.setPointerCapture(pointerId)
  if (pageCursor) {
    document.body.style.cursor = pageCursor
    document.body.style.userSelect = "none"
  }
  handle.addEventListener("pointermove", onMove)
  for (const type of END_EVENTS) handle.addEventListener(type, finish)
  return () => void stop()
}

/** Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel. */
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void {
  let tracking = true
  const stop = (cancelled: boolean) => {
    if (!tracking) return
    tracking = false
    if (move) window.removeEventListener("pointermove", move)
    window.removeEventListener("pointerup", onUp)
    window.removeEventListener("pointercancel", onCancel)
    end(cancelled)
  }
  const onUp = () => stop(false)
  const onCancel = () => stop(true)
  if (move) window.addEventListener("pointermove", move)
  window.addEventListener("pointerup", onUp)
  window.addEventListener("pointercancel", onCancel)
  return () => stop(true)
}
