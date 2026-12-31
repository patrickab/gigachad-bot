// Pointer input of the canvas's drawing layer: pen strokes, erasing and the drag of a rubber band.
"use client"

import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react"
import { withoutDrawn, type CanvasConnection, type CanvasDocument, type CanvasShape } from "@/lib/domain/canvasDocument"
import { inkOutlinePath } from "@/lib/drawing"
import { shapeAt, type ConnectionLine } from "@/lib/domain/diagramGeometry"
import { newConnection, newShape } from "@/features/editor/canvas/diagram/useDiagram"
import { diagramColorOf, recognizeShape } from "@/features/editor/canvas/ink/recognizeShape"
import type { InkSettings } from "@/features/editor/canvas/ink/InkTools"
import { ERASER_RADIUS_PX, appendPointerSamples, diagramTouchedByEraser, finishStroke, newStroke, pointerInkRole, pointerSample, strokesAfterErase } from "@/features/editor/canvas/ink/canvasInk"
import type { Band, RubberBand } from "@/features/editor/canvas/selection/useRubberBand"

const STRAIGHTEN_HOLD_MS = 500
const STRAIGHTEN_MOVE_TOLERANCE = 5 // screen px within which the pen counts as held still

// Pointer capture can still deliver a late event from another device, so only the pointer that began a gesture may extend or finish it
type Gesture = { kind: "draw" | "erase"; pointerId: number } | null

type ClientPoint = { clientX: number; clientY: number }

function movedBeyond(from: ClientPoint, to: ClientPoint, tolerance: number): boolean {
  const dx = to.clientX - from.clientX
  const dy = to.clientY - from.clientY
  return dx * dx + dy * dy > tolerance * tolerance
}

const CONNECT_MARGIN = 20 // canvas units around a shape where a line still reaches it

/** The connection a line from one shape to another stands for. */
function connectionAlong(points: number[][], { shapes }: CanvasDocument): CanvasConnection | null {
  const shapeNear = ([x, y]: number[]) => shapeAt(shapes, { x: x!, y: y! }, CONNECT_MARGIN)
  const from = shapeNear(points[0]!)
  const to = shapeNear(points.at(-1)!)
  return from && to && from !== to ? newConnection(from.id, to.id, from.color) : null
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
  /** The connections as drawn, for the eraser. */
  connectionLines: ReadonlyMap<string, ConnectionLine>
  rubberBand: RubberBand
  /** While Space is held a press pans instead of inking. */
  spaceDown: { readonly current: boolean }
  clearSelection: () => void
  onBandFinished: (band: Band, end: [number, number]) => void
}

/**
 * The stroke being drawn is written to `livePathRef` without rendering. Holding the pen still turns a closed outline into
 * its shape and straightens any other stroke, which connects two shapes when it leads from one to the other.
 */
export function useInkSurface({
  screenToCanvas, scaleRef, liveRef, applyChange, commit, snapshotOnce, endGesture,
  ink, connectionLines, rubberBand, spaceDown, clearSelection, onBandFinished,
}: InkSurfaceOptions) {
  const { tool: inkTool, width: inkWidth, highlighting, color: inkStrokeColor } = ink
  const { tool, isBanding, startBand, extendBand, finishBand } = rubberBand

  const [gesture, setGesture] = useState<Gesture>(null)
  const gestureRef = useRef<Gesture>(null)
  const writeGesture = (next: Gesture) => {
    gestureRef.current = next
    setGesture(next)
  }

  const pointsRef = useRef<number[][]>([])
  const livePathRef = useRef<SVGPathElement>(null)
  const redrawLive = () => {
    const pts = pointsRef.current
    livePathRef.current?.setAttribute("d", pts.length >= 2 ? inkOutlinePath(pts, inkWidth, highlighting) : "")
  }

  const straightenTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const straightenAnchor = useRef<ClientPoint | null>(null)
  const straightened = useRef(false)

  const armStraighten = (clientX: number, clientY: number) => {
    straightenAnchor.current = { clientX, clientY }
    clearTimeout(straightenTimer.current)
    straightenTimer.current = setTimeout(() => {
      const pts = pointsRef.current
      if (pts.length < 2) return
      const recognized = highlighting ? null : recognizeShape(pts)
      if (recognized) {
        const { doc } = liveRef.current
        writeGesture(null)
        pointsRef.current = []
        redrawLive()
        // Unfilled, as it often circles something
        const shape: CanvasShape = { ...newShape(recognized.kind, recognized.box, diagramColorOf(inkStrokeColor)), fill: "none" }
        commit({ ...doc, shapes: [...doc.shapes, shape] })
        return
      }
      straightened.current = true
      pointsRef.current = [pts[0]!, pts[pts.length - 1]!]
      redrawLive()
    }, STRAIGHTEN_HOLD_MS)
  }

  const cancelStraighten = () => {
    clearTimeout(straightenTimer.current)
    straightenAnchor.current = null
    straightened.current = false
  }

  useEffect(() => () => clearTimeout(straightenTimer.current), [])

  const finishErase = () => {
    writeGesture(null)
    endGesture()
  }

  const onPointerDown = (e: ReactPointerEvent<HTMLElement>) => {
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
    clearSelection()
    // Without an ink role the press falls through to the container, which pans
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
  }

  const onPointerMove = (e: ReactPointerEvent<HTMLElement>) => {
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
        const radius = ERASER_RADIUS_PX / scaleRef.current
        const strokes = strokesAfterErase(cur.strokes, ex, ey, radius)
        const touched = diagramTouchedByEraser(cur.shapes, connectionLines, ex, ey, radius)
        if (strokes.length !== cur.strokes.length || touched.size > 0) {
          snapshotOnce()
          applyChange(withoutDrawn({ ...cur, strokes }, touched))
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
  }

  // Also for pointercancel and lostpointercapture, so it runs twice for one release
  const onPointerUp = (e: ReactPointerEvent<HTMLElement>) => {
    const wasStraightened = straightened.current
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
        const connection = wasStraightened && !highlighting ? connectionAlong(pts, cur) : null
        if (connection) {
          commit({ ...cur, connections: [...cur.connections, connection] })
          return
        }
        commit({ ...cur, strokes: [...cur.strokes, newStroke(pts, { color: inkStrokeColor, width: inkWidth, highlight: highlighting })] })
      }
    }
  }

  return {
    svgHandlers: { onPointerDown, onPointerMove, onPointerUp, onPointerCancel: onPointerUp, onLostPointerCapture: onPointerUp },
    livePathRef,
    isDrawing: gesture?.kind === "draw",
    isErasing: gesture?.kind === "erase",
  }
}
