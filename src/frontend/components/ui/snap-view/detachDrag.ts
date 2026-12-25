// Dragging a view out of its tab, side panel or sidebar: its card resists for a moment, then the view pops free as a window under the pointer.
// - Popping free ends the pressed handle, so the page's root element takes over the pointer; it also keeps it over embedded pages
// - The window that opens carries the drag on (`SnapWindows`), so it lands on the other edges as well. Until it is open, an outline follows the pointer
import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react"
import { useReducedMotion } from "framer-motion"
import { capturePointerDrag, trackPointer } from "@/lib/pointer"
import { createStore } from "@/lib/store"
import { resistedPull } from "./magnet"
import { floatingRect, placeView, type SnapRect } from "./openViews"

const DRAG_START_PX = 4
/** A press that never moved further is still a click on the handle. */
const CLICK_PX = 12
/** The pointer holds the window at the middle of its bar. */
const GRIP_Y_PX = 12

/** A view that popped free and is still held. */
export interface FreeDrag {
  pointerId: number
  /** Where the pointer was when the window was at `rect`. */
  from: { x: number; y: number }
  rect: SnapRect
  /** The open view, null until its window opens. */
  id: string | null
  /** Ends following the pointer, for the window that goes on with it. */
  stop: () => void
}

export const freeDrag = createStore<FreeDrag | null>(null)

/** Follow the pointer with the view `detach` opens; it answers the view's id, null when nothing opened. */
async function popFree(pointerId: number, from: { x: number; y: number }, rect: SnapRect, detach: () => string | null | Promise<string | null>) {
  let isReleased = false
  const stop = capturePointerDrag(document.documentElement, pointerId, {
    pageCursor: "grabbing",
    onMove: ({ clientX: x, clientY: y }) => {
      drag = { ...drag, from: { x, y }, rect: { ...rect, x: rect.x + x - from.x, y: Math.max(0, rect.y + y - from.y) } }
      freeDrag.set(drag)
    },
  })
  // Also when the window that carries the drag on goes away in the middle of it
  trackPointer(null, () => {
    isReleased = true
    if (freeDrag.get()?.id) freeDrag.set(null)
  })
  let drag: FreeDrag = { pointerId, from, rect, id: null, stop }
  freeDrag.set(drag)
  let id: string | null = null
  // The move that popped it free still bubbles up to `onMove`, which must keep the id
  try {
    const opened = detach()
    // Not awaited when it is known: the window takes over in the same frame
    id = typeof opened === "string" || opened === null ? opened : await opened
  } finally {
    drag = { ...drag, id }
    if (id !== null && !isReleased) freeDrag.set(drag)
    else {
      stop()
      freeDrag.set(null)
      if (id !== null) placeView(id, drag.rect)
    }
  }
}

/** Let the card spring back to its place. */
function release(card: HTMLElement | null) {
  if (!card?.style.translate) return
  const pulled = card.style.translate
  card.style.translate = ""
  card.animate?.([{ translate: pulled }, { translate: "0 0" }], { duration: 160, easing: "cubic-bezier(0.2, 1.3, 0.4, 1)" })
}

/**
 * The press handler of a handle that takes a view out of its place; `onDetach` opens its window at the given place once it popped free, and answers the view's id or null.
 *
 * - `id` is the open view's, undefined for one that shows only in a tab of its own
 * - Unmounting or another `subject` (what the handle takes out was deleted or renamed elsewhere) before that ends the drag without detaching
 */
export function useDetachDrag({ subject, id }: { subject: string; id?: string }, onDetach: (rect: SnapRect) => string | null | Promise<string | null>): (event: ReactPointerEvent<HTMLElement>) => void {
  const reduceMotion = useReducedMotion()
  const stopDrag = useRef<(() => void) | null>(null)
  useEffect(() => () => {
    stopDrag.current?.()
    stopDrag.current = null
  }, [subject])
  return (event) => {
    if (event.button !== 0) return
    const { pointerId } = event
    const start = { x: event.clientX, y: event.clientY }
    const card = reduceMotion ? null : event.currentTarget.closest("aside")
    let furthest = 0
    // A drag whose release never arrived ends here
    stopDrag.current?.()
    const stop = capturePointerDrag(event.currentTarget, pointerId, {
      onMove: ({ clientX: x, clientY: y }) => {
        const dx = x - start.x
        const dy = y - start.y
        furthest = Math.max(furthest, Math.hypot(dx, dy))
        if (furthest < DRAG_START_PX) return
        const pull = resistedPull(dx, dy)
        if (pull) {
          if (card) card.style.translate = `${pull.x}px ${pull.y}px`
          return
        }
        stopDrag.current = null
        stop()
        if (card) card.style.translate = ""
        const size = floatingRect(id)
        const rect = { ...size, x: x - size.width / 2, y: Math.max(0, y - GRIP_Y_PX) }
        void popFree(pointerId, { x, y }, rect, () => onDetach(rect))
      },
      onEnd: () => {
        stopDrag.current = null
        release(card)
        if (furthest < CLICK_PX) return
        // The release also clicks the handle, which would take the view out after all
        const swallow = (click: MouseEvent) => { click.stopPropagation(); click.preventDefault() }
        window.addEventListener("click", swallow, { capture: true, once: true })
        setTimeout(() => window.removeEventListener("click", swallow, { capture: true }))
      },
    })
    stopDrag.current = () => { stop(); release(card) }
  }
}
