// Follows the pointer through a drag, captured by a handle or on the whole window.

const END_EVENTS = ["pointerup", "pointercancel", "lostpointercapture"] as const

/**
 * Captures the pointer on `handle`, also over embedded pages, and reports its moves until release, cancel or lost capture, then runs `onEnd` once.
 *
 * - `pageCursor` shows on the whole page while dragging, which then selects no text
 * - The returned function stops the drag without calling `onEnd`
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
    // Bubbled up from a child that lost the capture to `handle`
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

/** Follows the pointer until it lifts or is cancelled, then runs `end`. The returned function ends it early, as a cancel. */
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
