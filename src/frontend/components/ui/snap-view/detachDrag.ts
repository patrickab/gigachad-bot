// Dragging a view out of its tab, side panel or sidebar: its card resists and springs back, an outline pops free, and the window opens where it is let go.
// - The view stays where it is until then, so the pressed handle lives as long as its drag
// - `SnapWindows` draws the outline
import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react"
import { useReducedMotion } from "framer-motion"
import { capturePointerDrag } from "@/lib/pointer"
import { createStore } from "@/lib/store"
import { landingPlaces, resistedPull, type DropTarget } from "./magnet"
import { floatingRect, type SnapRect } from "./openViews"

const DRAG_START_PX = 4
/** A press that never moved further is still a click on the handle. */
const CLICK_PX = 24
/** The pointer holds the coming window at the middle of its bar. */
const GRIP_Y_PX = 12

/** Where the view that popped free would open and the place it came from, null while none is free. */
export const detachOutline = createStore<{ rect: SnapRect; docked: SnapRect } | null>(null)

/** Let the card spring back to its place. */
function release(card: HTMLElement | null) {
  if (!card?.style.translate) return
  const pulled = card.style.translate
  card.style.translate = ""
  card.animate?.([{ translate: pulled }, { translate: "0 0" }], { duration: 240, easing: "cubic-bezier(0.2, 1.5, 0.4, 1)" })
}

/**
 * The press handler of a handle that takes a view out of its place `from`; `onDetach` gets the window's place once it popped free and is let go.
 *
 * - `id` is the open view's, undefined for one that shows only in a tab of its own
 * - Unmounting or another `subject` (what the handle takes out was deleted or renamed elsewhere) ends the drag without detaching
 */
export function useDetachDrag({ subject, id, from }: { subject: string; id?: string; from: DropTarget }, onDetach: (rect: SnapRect) => void): (event: ReactPointerEvent<HTMLElement>) => void {
  const reduceMotion = useReducedMotion()
  const stopDrag = useRef<(() => void) | null>(null)
  useEffect(() => () => {
    if (!stopDrag.current) return
    stopDrag.current()
    stopDrag.current = null
    detachOutline.set(null)
  }, [subject])
  return (event) => {
    if (event.button !== 0) return
    const start = { x: event.clientX, y: event.clientY }
    const size = floatingRect(id)
    const docked = landingPlaces()[from]
    const card = reduceMotion ? null : event.currentTarget.closest("aside")
    let furthest = 0
    // A drag whose release never arrived ends here
    stopDrag.current?.()
    detachOutline.set(null)
    const stop = capturePointerDrag(event.currentTarget, event.pointerId, {
      onMove: (move) => {
        const dx = move.clientX - start.x
        const dy = move.clientY - start.y
        furthest = Math.max(furthest, Math.hypot(dx, dy))
        if (furthest < DRAG_START_PX) return
        // Once free it stays free, also back over its old place
        const pull = detachOutline.get() ? null : resistedPull(dx, dy)
        if (pull) {
          if (card) card.style.translate = `${pull.x}px ${pull.y}px`
          return
        }
        release(card)
        detachOutline.set({ rect: { ...size, x: move.clientX - size.width / 2, y: Math.max(0, move.clientY - GRIP_Y_PX) }, docked })
      },
      onEnd: () => {
        stopDrag.current = null
        release(card)
        if (furthest < CLICK_PX) return
        const free = detachOutline.get()
        detachOutline.set(null)
        // The release also clicks the handle, which would act a second time
        const swallow = (click: MouseEvent) => { click.stopPropagation(); click.preventDefault() }
        window.addEventListener("click", swallow, { capture: true, once: true })
        setTimeout(() => window.removeEventListener("click", swallow, { capture: true }))
        if (free) onDetach(free.rect)
      },
    })
    stopDrag.current = () => { stop(); release(card) }
  }
}
