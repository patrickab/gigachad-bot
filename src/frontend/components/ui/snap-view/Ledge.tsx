// The grip on the top edge of a view that lives in two places, large in the center or in the left sidebar: dragged sideways or tapped, it takes the view to the other one.
"use client"

import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react"
import { createPortal } from "react-dom"
import { capturePointerDrag } from "@/lib/pointer"
import { swallowNextClick } from "./detachDrag"
import { LANDING_CLASS } from "./frame"
import { landingPlaces } from "./magnet"
import type { SnapRect } from "./openViews"

/** A shorter drag leaves the view where it is. */
const MOVE_PX = 80
/** A press that never moved further is a tap. */
const TAP_PX = 12

interface LedgeProps {
  /** Where the view lies now. */
  place: "center" | "sidebar"
  noun: string
  /** Take the view to the other place. */
  onMove: () => void
}

/** Its host is positioned and as wide as the view. */
export function Ledge({ place, noun, onMove }: LedgeProps) {
  const [landing, setLanding] = useState<SnapRect | null>(null)
  const stopDrag = useRef<(() => void) | null>(null)
  useEffect(() => () => stopDrag.current?.(), [])
  const startDrag = (event: ReactPointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    const startX = event.clientX
    const startY = event.clientY
    const target = landingPlaces()[place === "center" ? "sidebar" : "tab"]
    let isFarEnough = false
    let isTap = true
    // A second finger takes the drag over
    stopDrag.current?.()
    stopDrag.current = capturePointerDrag(event.currentTarget, event.pointerId, {
      pageCursor: "grabbing",
      onMove: ({ clientX, clientY }) => {
        const towardsTarget = place === "center" ? startX - clientX : clientX - startX
        isTap &&= Math.hypot(clientX - startX, clientY - startY) < TAP_PX
        isFarEnough = towardsTarget >= MOVE_PX
        setLanding(isFarEnough ? target : null)
      },
      onEnd: () => {
        stopDrag.current = null
        setLanding(null)
        if (!isTap) swallowNextClick()
        if (isFarEnough) onMove()
      },
    })
  }
  return <>
    <button
      type="button"
      aria-label={place === "center" ? `Move ${noun} to sidebar` : `Show ${noun} large`}
      onPointerDown={startDrag}
      onClick={onMove}
      // The grip is small, what takes the pen is not
      className="group/ledge pointer-events-auto absolute left-1/2 top-0 z-50 flex h-4 w-28 -translate-x-1/2 cursor-grab touch-none select-none justify-center pt-1 outline-none active:cursor-grabbing"
    >
      <span className="h-1 w-10 rounded-full bg-ink-faint/50 transition-[width,background-color] group-hover/ledge:w-14 group-hover/ledge:bg-ink-muted group-focus-visible/ledge:w-14 group-focus-visible/ledge:bg-ink motion-reduce:transition-none" />
    </button>
    {landing && createPortal(
      <div data-ledge-landing className={`${LANDING_CLASS} pointer-events-none fixed z-[80]`} style={{ left: landing.x, top: landing.y, width: landing.width, height: landing.height }} />,
      document.body,
    )}
  </>
}
