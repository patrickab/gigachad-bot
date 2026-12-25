// Pointer input of the canvas's drawing layer, by the ink rules of `canvasInk`: strokes, erasing and the drag of a rubber band.
// - Strokes and erases capture their pointer, so their release arrives here wherever it happens
// - Release, cancel and lost capture share one handler, which runs twice for one release
"use client"

import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"
import { inkOutlinePath } from "@/lib/drawing"
import type { InkSettings } from "@/features/editor/canvas/CanvasToolbar"
import { ERASER_RADIUS_PX, appendPointerSamples, finishStroke, newStroke, pointerInkRole, pointerSample, strokesAfterErase } from "@/features/editor/canvas/ink/canvasInk"
import type { Band, RubberBand } from "@/features/editor/canvas/selection/useRubberBand"

const STRAIGHTEN_HOLD_MS = 500 // hold the pen still mid-stroke to snap it into a straight line
const STRAIGHTEN_MOVE_TOLERANCE = 5 // px of client movement that resets the "holding still" timer

/** The ink gesture in flight. Pointer capture can still deliver a late event from another device, so only the pointer that began a gesture may extend or finish it. */
type Gesture = { kind: "draw" | "erase"; pointerId: number } | null

type ClientPoint = { clientX: number; clientY: number }

function movedBeyond(from: ClientPoint, to: ClientPoint, tolerance: number): boolean {
  const dx = to.clientX - from.clientX
  const dy = to.clientY - from.clientY
  return dx * dx + dy * dy > tolerance * tolerance
}

interface InkSurfaceOptions {
  screenToCanvas: (clientX: number, clientY: number) => [number, number]
  scaleRef: { readonly current: number }
  liveRef: { readonly current: { doc: CanvasDocument } }
  applyChange: (next: CanvasDocument) => void
  commit: (next: CanvasDocument) => void
  snapshotOnce: () => void
  endGesture: () => void
  ink: InkSettings
  rubberBand: RubberBand
  /** Space held: the press pans instead of inking. */
  spaceDown: { readonly current: boolean }
  clearSelection: () => void
  /** A released band, with the canvas point it ended at. */
  onBandFinished: (band: Band, end: [number, number]) => void
}

/**
 * Pointer handling of the canvas's drawing layer: pen strokes, the eraser and rubber bands.
 *
 * - The in-progress stroke lives in a ref and renders imperatively through `livePathRef`, so a pointermove never re-renders the editor
 * - Holding the pen still mid-stroke snaps the stroke into a straight line from its start
 */
export function useInkSurface({
  screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
  ink, rubberBand, spaceDown, clearSelection, onBandFinished,
}: InkSurfaceOptions) {
  const { tool: inkTool, width: inkWidth, highlighting, color: inkStrokeColor } = ink
  const { tool, isBanding, startBand, extendBand, finishBand } = rubberBand

  const [gesture, setGesture] = useState<Gesture>(null)
  // The ref is the synchronous truth for the pointer handlers; the state drives rendering.
  const gestureRef = useRef<Gesture>(null)
  const writeGesture = useCallback((next: Gesture) => {
    gestureRef.current = next
    setGesture(next)
  }, [])

  const pointsRef = useRef<number[][]>([])
  const livePathRef = useRef<SVGPathElement>(null)
  const redrawLive = useCallback(() => {
    const pts = pointsRef.current
    livePathRef.current?.setAttribute("d", pts.length >= 2 ? inkOutlinePath(pts, inkWidth, highlighting) : "")
  }, [inkWidth, highlighting])

  // Straighten-on-hold: pausing mid-stroke for STRAIGHTEN_HOLD_MS snaps the in-progress
  // freehand stroke to a straight line from its start to the hold point.
  const straightenTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const straightenAnchor = useRef<ClientPoint | null>(null)
  const straightened = useRef(false)

  const armStraighten = useCallback((clientX: number, clientY: number) => {
    straightenAnchor.current = { clientX, clientY }
    clearTimeout(straightenTimer.current)
    straightenTimer.current = setTimeout(() => {
      const pts = pointsRef.current
      if (pts.length < 2) return
      straightened.current = true
      pointsRef.current = [pts[0]!, pts[pts.length - 1]!]
      redrawLive()
    }, STRAIGHTEN_HOLD_MS)
  }, [redrawLive])

  const cancelStraighten = useCallback(() => {
    clearTimeout(straightenTimer.current)
    straightenAnchor.current = null
    straightened.current = false
  }, [])

  useEffect(() => () => clearTimeout(straightenTimer.current), [])

  const finishErase = useCallback(() => {
    writeGesture(null)
    endGesture()
  }, [writeGesture, endGesture])

  const onPointerDown = useCallback((e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.pointerType === "touch") return
    if (spaceDown.current) return
    const current = gestureRef.current
    const isErasingWithOtherPointer = current?.kind === "erase" && current.pointerId !== e.pointerId
    if (isErasingWithOtherPointer) return
    if (tool !== "draw") {
      if (e.button !== 0) return
      e.stopPropagation()
      e.currentTarget.setPointerCapture(e.pointerId)
      startBand(tool, screenToCanvas(e.clientX, e.clientY))
      return
    }
    // drawing/erasing directly on the canvas counts as "outside" the selection
    clearSelection()
    // The mouse inks only with a selected tool, otherwise its drag falls through to the container and pans.
    const role = pointerInkRole(e, inkTool)
    if (!role) return
    // The pen's eraser end (button 5) erases without claiming the press.
    if (e.button === 0) e.stopPropagation()
    e.currentTarget.setPointerCapture(e.pointerId)
    writeGesture({ kind: role, pointerId: e.pointerId })
    if (role === "erase") return
    pointsRef.current = [pointerSample(e, screenToCanvas)]
    redrawLive()
    armStraighten(e.clientX, e.clientY)
  }, [spaceDown, tool, inkTool, screenToCanvas, startBand, clearSelection, writeGesture, redrawLive, armStraighten])

  const onPointerMove = useCallback((e: ReactPointerEvent<SVGSVGElement>) => {
    if (e.pointerType === "touch") return
    if (isBanding()) {
      extendBand(screenToCanvas(e.clientX, e.clientY))
      return
    }
    const current = gestureRef.current
    switch (current?.kind) {
      case "erase": {
        if (e.pointerId !== current.pointerId) return
        // The release can get lost, e.g. to a window the system opened mid-press.
        if (e.buttons === 0) { finishErase(); return }
        const [ex, ey] = screenToCanvas(e.clientX, e.clientY)
        const cur = liveRef.current.doc
        const updated = strokesAfterErase(cur.strokes, ex, ey, ERASER_RADIUS_PX / scaleRef.current)
        if (updated.length !== cur.strokes.length) {
          snapshotOnce()
          applyChange({ ...cur, strokes: updated })
        }
        return
      }
      case "draw": {
        if (e.pointerId !== current.pointerId) return
        if (straightened.current) {
          pointsRef.current = [pointsRef.current[0]!, pointerSample(e, screenToCanvas)]
          redrawLive()
          return
        }
        if (straightenAnchor.current && movedBeyond(straightenAnchor.current, e, STRAIGHTEN_MOVE_TOLERANCE)) armStraighten(e.clientX, e.clientY)
        appendPointerSamples(pointsRef.current, e.nativeEvent, screenToCanvas)
        redrawLive()
      }
    }
  }, [isBanding, extendBand, screenToCanvas, finishErase, liveRef, scaleRef, snapshotOnce, applyChange, redrawLive, armStraighten])

  // Also bound to pointercancel and lostpointercapture.
  const onPointerUp = useCallback((e: ReactPointerEvent<SVGSVGElement>) => {
    cancelStraighten()
    if (e.pointerType === "touch") return
    const band = finishBand()
    if (band) {
      onBandFinished(band, screenToCanvas(e.clientX, e.clientY))
      return
    }
    const current = gestureRef.current
    switch (current?.kind) {
      case "erase":
        if (e.pointerId === current.pointerId) finishErase()
        return
      case "draw": {
        if (e.pointerId !== current.pointerId) return
        writeGesture(null)
        const pts = finishStroke(pointsRef.current, e, screenToCanvas)
        pointsRef.current = []
        redrawLive()
        if (!pts) return
        const cur = liveRef.current.doc
        commit({ ...cur, strokes: [...cur.strokes, newStroke(pts, { color: inkStrokeColor, width: inkWidth, highlight: highlighting })] })
      }
    }
  }, [cancelStraighten, finishBand, onBandFinished, screenToCanvas, writeGesture, finishErase, redrawLive, liveRef, commit, inkStrokeColor, inkWidth, highlighting])

  return {
    svgHandlers: { onPointerDown, onPointerMove, onPointerUp, onPointerCancel: onPointerUp, onLostPointerCapture: onPointerUp },
    livePathRef,
    isDrawing: gesture?.kind === "draw",
    isErasing: gesture?.kind === "erase",
  }
}
