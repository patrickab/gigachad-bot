// Pointer handling of the canvas area: focus, panning, the pen's side button and where typing starts a note.
"use client"

import { useCallback, useRef, useState, type PointerEvent as ReactPointerEvent } from "react"
import { useEventListener } from "@/hooks/useEventListener"
import { isToolButton, type RubberBand } from "@/features/editor/canvas/selection/useRubberBand"

interface CanvasPointerOptions {
  isTabActive: boolean
  screenToCanvas: (clientX: number, clientY: number) => [number, number]
  pointerPointRef: { current: [number, number] | null }
  rubberBand: RubberBand
  clearSelection: () => void
  startPan: (e: ReactPointerEvent) => void
  movePan: (e: ReactPointerEvent) => void
  endPan: () => void
}

export function useCanvasPointer({ isTabActive, screenToCanvas, pointerPointRef, rubberBand, clearSelection, startPan, movePan, endPan }: CanvasPointerOptions) {
  const { tool, toolButtonDown, toolButtonUp } = rubberBand
  const spaceDown = useRef(false)
  useEventListener("window", "keydown", (e) => { if (e.code === "Space" && !e.repeat) spaceDown.current = true }, { active: isTabActive })
  useEventListener("window", "keyup", (e) => { if (e.code === "Space") spaceDown.current = false }, { active: isTabActive })

  const [pointerIsPen, setPointerIsPen] = useState(false)
  const lastPointerTypeRef = useRef<string>("mouse")

  const onPointerDown = useCallback((e: ReactPointerEvent) => {
    if (e.pointerType === "touch") return
    ;(e.currentTarget as HTMLElement).focus({ preventScroll: true })
    pointerPointRef.current = screenToCanvas(e.clientX, e.clientY)
    if (tool !== "draw") return
    // The selection's lasso and handle stop their press, so one that arrives here is outside the selection
    clearSelection()
    if (isToolButton(e)) {
      e.preventDefault()
      ;(e.target as Element).setPointerCapture(e.pointerId)
      toolButtonDown(e.clientX, e.clientY)
      return
    }
    if ((e.button === 0 && (spaceDown.current || e.pointerType === "mouse")) || (e.button === 2 && e.pointerType === "mouse")) startPan(e)
  }, [tool, pointerPointRef, screenToCanvas, clearSelection, toolButtonDown, startPan])

  const onPointerMove = useCallback((e: ReactPointerEvent) => {
    if (e.pointerType === "touch") return
    pointerPointRef.current = screenToCanvas(e.clientX, e.clientY)
    if (e.pointerType !== lastPointerTypeRef.current) {
      lastPointerTypeRef.current = e.pointerType
      setPointerIsPen(e.pointerType === "pen")
    }
    movePan(e)
  }, [pointerPointRef, screenToCanvas, movePan])

  const onPointerUp = useCallback((e: ReactPointerEvent) => {
    if (e.pointerType === "touch") return
    if (isToolButton(e)) { toolButtonUp(); return }
    endPan()
  }, [toolButtonUp, endPan])

  return { spaceDown, pointerIsPen, containerHandlers: { onPointerDown, onPointerMove, onPointerUp } }
}
