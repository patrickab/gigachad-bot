// The wheel of every surface that pans and zooms: a mouse wheel zooms, a trackpad pans.
// Free of React and of path aliases, because the repo map's own page loads it too.

/** Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone. */
export const OWN_WHEEL_ATTRIBUTE = "data-own-wheel"

/** The scale browsers report a trackpad pinch in. */
const PIXELS_PER_ZOOM_E_FOLD = 100
/** Caps one wheel event, so a mouse notch of 100 px and more is no jump. */
const MAX_ZOOM_PIXELS = 12
const PIXELS_PER_LINE = 20
/** What browsers report as `wheelDelta` for one notch of a mouse wheel. */
const NOTCH_WHEEL_DELTA = 120
/** Wheel events closer together than this belong to one gesture. */
const WHEEL_GESTURE_GAP_MS = 200

/** Whether a wheel event that starts a gesture comes from a mouse wheel; a free-spinning one counts as a trackpad. */
function isMouseWheelNotch(event: WheelEvent & { wheelDeltaY?: number }): boolean {
  if (event.deltaMode !== WheelEvent.DOM_DELTA_PIXEL) return true
  const wheelDelta = event.wheelDeltaY ?? 0
  return event.deltaX === 0 && wheelDelta !== 0 && wheelDelta % NOTCH_WHEEL_DELTA === 0
}

/** Whether the target lies in a list that scrolls, inside what React Flow's `nowheel` class marks. */
function isOverScrollableContent(target: Element): boolean {
  const content = target.closest(".nowheel")
  for (let element: Element | null = target; content?.contains(element); element = element!.parentElement) {
    const isScrollable = /auto|scroll/.test(getComputedStyle(element!).overflowY)
    if (isScrollable && element!.scrollHeight > element!.clientHeight) return true
  }
  return false
}

export interface WheelGestures {
  /** Takes only a wheel with ctrl or cmd and leaves any other to the page around the surface. */
  isZoomOnly?: boolean
  /** A wheel over such a target belongs to something nested. */
  ignoreTarget?: (target: Element) => boolean
  /** Told how far the fingers scrolled, in screen px. */
  onPan: (delta: { x: number; y: number }) => void
  /** `anchor` is the pointer, relative to the box. */
  onZoom: (factor: number, anchor: { x: number; y: number }) => void
}

/** Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. Returns what ends it. */
export function listenToWheelGestures(box: Element & GlobalEventHandlers, { isZoomOnly = false, ignoreTarget, onPan, onZoom }: WheelGestures): () => void {
  let isMouse = false
  let lastEventMs = -Infinity
  const handleWheel = (event: WheelEvent) => {
    const isZoomKeyHeld = event.ctrlKey || (isZoomOnly && event.metaKey)
    if (isZoomOnly && !isZoomKeyHeld) return
    if (ignoreTarget?.(event.target as Element)) return
    if (!isZoomKeyHeld && isOverScrollableContent(event.target as Element)) return
    // Neither the page nor a canvas around this surface takes the wheel too
    event.preventDefault()
    event.stopPropagation()
    const isNewGesture = event.timeStamp - lastEventMs > WHEEL_GESTURE_GAP_MS
    if (isNewGesture) isMouse = isMouseWheelNotch(event)
    lastEventMs = event.timeStamp

    const pixelsPerUnit = event.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? 1 : PIXELS_PER_LINE
    const delta = { x: event.deltaX * pixelsPerUnit, y: event.deltaY * pixelsPerUnit }
    if (!isZoomKeyHeld && !isMouse) {
      onPan(delta)
      return
    }
    const { left, top } = box.getBoundingClientRect()
    const zoomPixels = Math.max(-MAX_ZOOM_PIXELS, Math.min(MAX_ZOOM_PIXELS, delta.y))
    onZoom(Math.exp(-zoomPixels / PIXELS_PER_ZOOM_E_FOLD), { x: event.clientX - left, y: event.clientY - top })
  }
  // Not through React, whose wheel listeners are passive and cannot keep the page from zooming
  box.addEventListener("wheel", handleWheel, { capture: true, passive: false })
  // Keeps the desktop app from zooming along
  box.setAttribute(OWN_WHEEL_ATTRIBUTE, "")
  return () => {
    box.removeEventListener("wheel", handleWheel, { capture: true })
    box.removeAttribute(OWN_WHEEL_ATTRIBUTE)
  }
}
