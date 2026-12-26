// The wheel of every surface that pans and zooms: diagrams and the drawing canvas.
// - A mouse wheel zooms, a trackpad pans; browsers name neither, `isMouseWheelNotch` tells them apart
// - While enabled the surface is marked with `OWN_WHEEL_ATTRIBUTE`, so the desktop app does not zoom along
import { useEffect, type RefObject } from "react"
import type { Point } from "@/lib/domain/edgeRouting"
import { OWN_WHEEL_ATTRIBUTE } from "@/lib/platform/desktop"

/** Wheel pixels that zoom by a factor of e, the scale browsers report a trackpad pinch in. */
const PIXELS_PER_ZOOM_E_FOLD = 100
/** Caps one wheel event, so a mouse notch (100 px and more) is a step of 13 % and not a jump. */
const MAX_ZOOM_PIXELS = 12
const PIXELS_PER_LINE = 20
/** What every browser reports as `wheelDelta` for one notch of a mouse wheel. */
const NOTCH_WHEEL_DELTA = 120
/** Wheel events closer together than this belong to one gesture, made on one device. */
const WHEEL_GESTURE_GAP_MS = 200

/**
 * Whether a wheel event that starts a gesture comes from a mouse wheel.
 *
 * - A notch arrives as whole lines, or as a vertical `wheelDelta` in multiples of 120
 * - A trackpad starts with a few pixels, often on both axes; so does a free-spinning mouse wheel, which then pans
 */
function isMouseWheelNotch(event: WheelEvent & { wheelDeltaY?: number }): boolean {
  if (event.deltaMode !== WheelEvent.DOM_DELTA_PIXEL) return true
  const wheelDelta = event.wheelDeltaY ?? 0
  return event.deltaX === 0 && wheelDelta !== 0 && wheelDelta % NOTCH_WHEEL_DELTA === 0
}

/** Whether the wheel belongs to a list inside a card, which React Flow's `nowheel` class marks, and which has more to scroll. */
function isOverScrollableContent(target: Element): boolean {
  const content = target.closest(".nowheel")
  for (let element: Element | null = target; content?.contains(element); element = element!.parentElement) {
    const isScrollable = /auto|scroll/.test(getComputedStyle(element!).overflowY)
    if (isScrollable && element!.scrollHeight > element!.clientHeight) return true
  }
  return false
}

/** Pans with a trackpad's two fingers, zooms at the pointer with its pinch, ctrl+wheel or a mouse wheel. The callbacks must be stable: a new one starts a new gesture. */
export function useWheelGestures(boxRef: RefObject<HTMLElement | null>, { isEnabled = true, isZoomOnly = false, ignoreTarget, onPan, onZoom }: {
  isEnabled?: boolean
  /** Leaves a wheel without ctrl to the page around the surface, which then keeps scrolling. */
  isZoomOnly?: boolean
  /** A wheel over a target for which this returns true belongs to something nested and is left alone. */
  ignoreTarget?: (target: Element) => boolean
  onPan: (delta: Point) => void
  onZoom: (factor: number, anchor: Point) => void
}) {
  useEffect(() => {
    const box = boxRef.current
    if (!box || !isEnabled) return
    let isMouse = false
    let lastEventMs = -Infinity
    const handleWheel = (event: WheelEvent) => {
      if (isZoomOnly && !event.ctrlKey) return
      if (ignoreTarget?.(event.target as Element)) return
      if (!event.ctrlKey && isOverScrollableContent(event.target as Element)) return
      // Neither the page nor a canvas around this surface takes the wheel too
      event.preventDefault()
      event.stopPropagation()
      const isNewGesture = event.timeStamp - lastEventMs > WHEEL_GESTURE_GAP_MS
      if (isNewGesture) isMouse = isMouseWheelNotch(event)
      lastEventMs = event.timeStamp

      const pixelsPerUnit = event.deltaMode === WheelEvent.DOM_DELTA_PIXEL ? 1 : PIXELS_PER_LINE
      const delta = { x: event.deltaX * pixelsPerUnit, y: event.deltaY * pixelsPerUnit }
      if (!event.ctrlKey && !isMouse) {
        onPan(delta)
        return
      }
      const { left, top } = box.getBoundingClientRect()
      const zoomPixels = Math.max(-MAX_ZOOM_PIXELS, Math.min(MAX_ZOOM_PIXELS, delta.y))
      onZoom(Math.exp(-zoomPixels / PIXELS_PER_ZOOM_E_FOLD), { x: event.clientX - left, y: event.clientY - top })
    }
    // Not through React, whose wheel listeners are passive and cannot keep the page from zooming
    box.addEventListener("wheel", handleWheel, { capture: true, passive: false })
    box.setAttribute(OWN_WHEEL_ATTRIBUTE, "")
    return () => {
      box.removeEventListener("wheel", handleWheel, { capture: true })
      box.removeAttribute(OWN_WHEEL_ATTRIBUTE)
    }
  }, [boxRef, isEnabled, isZoomOnly, ignoreTarget, onPan, onZoom])
}
