// Freehand input on the architecture diagram: a closed pen stroke becomes an element, the lasso selects what it encloses.
import { useCallback, useEffect, useRef, useState, type Dispatch, type PointerEvent as ReactPointerEvent, type SetStateAction } from "react"
import { NODE_MIN_HEIGHT, NODE_MIN_WIDTH, type GraphFlowEdge, type GraphFlowInstance } from "@/features/editor/architecture/architectureFlow"
import { trackPointer } from "@/lib/pointer"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { pointInPolygon, pointsBounds } from "@/lib/drawing"
import { centre, type Point, type Rect, type RouteCard } from "@/lib/domain/edgeRouting"

/** In the points' own coordinate space. */
const MIN_DRAW_SIZE = 30
/** How far apart a loop's ends may be, as a share of its length. */
const MAX_OPEN_GAP_RATIO = 0.3

const boundsOf = (points: readonly Point[]) => pointsBounds(points.map(({ x, y }) => [x, y]))

/** The box around a freehand loop; null for an open stroke or a loop too small to be meant. */
export function drawnBox(points: Point[]): Rect | null {
  const bounds = points.length < 3 ? null : boundsOf(points)
  if (!bounds) return null
  const { minX, minY } = bounds
  const width = bounds.maxX - minX
  const height = bounds.maxY - minY
  if (Math.max(width, height) < MIN_DRAW_SIZE) return null

  let pathLength = 0
  for (let index = 1; index < points.length; index += 1) pathLength += Math.hypot(points[index].x - points[index - 1].x, points[index].y - points[index - 1].y)
  const gap = Math.hypot(points[points.length - 1].x - points[0].x, points[points.length - 1].y - points[0].y)
  if (pathLength === 0 || gap / pathLength > MAX_OPEN_GAP_RATIO) return null
  return { x: minX, y: minY, width, height }
}

/** A stroke smaller than this on the screen, at any zoom, is a tap. */
const DRAW_MIN_SCREEN_SIZE = 30
const isTap = (points: readonly Point[]) => {
  const bounds = boundsOf(points)
  return !bounds || Math.max(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY) < DRAW_MIN_SCREEN_SIZE
}

/**
 * Pen drawing, which needs no tool, and the lasso, which selects the nodes whose centres it encloses.
 * The elements that take `onPanePointerDown` and `lassoOverlay` must fill the canvas box: `preview`, an SVG path, is placed by them.
 */
export function useSurfaceDrawing({ flow, readOnly, cards, selectNodes, setEdges, addDraft }: {
  flow: GraphFlowInstance | null
  readOnly: boolean
  cards: readonly RouteCard[]
  selectNodes: (ids: ReadonlySet<string>) => void
  setEdges: Dispatch<SetStateAction<GraphFlowEdge[]>>
  addDraft: (box: Rect) => void
}) {
  const [lasso, setLasso] = useState(false)
  useEscapeLayer(() => setLasso(false), lasso)
  // Screen pixels, in a ref so that the surface renders once per frame, not once per pointer sample
  const drawPointsRef = useRef<Point[]>([])
  const drawFrameRef = useRef<number | null>(null)
  /** The stroke in progress; `left` and `top` are the canvas box's place on the screen. */
  const [drawPreview, setDrawPreview] = useState<{ left: number, top: number, points: Point[] } | null>(null)
  useEffect(() => () => { if (drawFrameRef.current !== null) cancelAnimationFrame(drawFrameRef.current) }, [])
  const startDraw = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const { left, top } = event.currentTarget.getBoundingClientRect()
    drawPointsRef.current = [{ x: event.clientX, y: event.clientY }]
    setDrawPreview({ left, top, points: [...drawPointsRef.current] })
  }, [])
  const onDrawPointerMove = useCallback((event: { clientX: number, clientY: number }) => {
    if (drawPointsRef.current.length === 0) return
    drawPointsRef.current.push({ x: event.clientX, y: event.clientY })
    if (drawFrameRef.current !== null) return
    drawFrameRef.current = requestAnimationFrame(() => {
      drawFrameRef.current = null
      setDrawPreview((current) => current && { ...current, points: [...drawPointsRef.current] })
    })
  }, [])
  /** Ends the stroke without an effect; answers its points. */
  const cancelDraw = useCallback(() => {
    if (drawFrameRef.current !== null) { cancelAnimationFrame(drawFrameRef.current); drawFrameRef.current = null }
    const points = drawPointsRef.current
    drawPointsRef.current = []
    setDrawPreview(null)
    return points
  }, [])
  const finishDraw = useCallback(() => {
    const points = cancelDraw()
    if (!flow || points.length === 0) return
    const tap = isTap(points)
    if (lasso) {
      // A tap clears the selection
      const polygon = tap ? [] : points.map((p): [number, number] => { const at = flow.screenToFlowPosition(p); return [at.x, at.y] })
      const picked = new Set(cards.filter((card) => {
        const middle = centre(card)
        return pointInPolygon(middle.x, middle.y, polygon)
      }).map((card) => card.id))
      selectNodes(picked)
      setEdges((current) => current.map((edge) => ({ ...edge, selected: picked.has(edge.source) && picked.has(edge.target) })))
      // The overlay would swallow the drag that moves the selection
      if (picked.size > 0) setLasso(false)
      return
    }
    if (tap) return
    const box = drawnBox(points.map((p) => flow.screenToFlowPosition(p)))
    if (box) addDraft({ x: box.x, y: box.y, width: Math.max(NODE_MIN_WIDTH, Math.round(box.width)), height: Math.max(NODE_MIN_HEIGHT, Math.round(box.height)) })
  }, [cancelDraw, flow, addDraft, lasso, cards, selectNodes, setEdges])
  // Only the pen draws, on the bare canvas and on unselected cards. Not by pointer capture, which would keep the click from the pane.
  const onPanePointerDown = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (readOnly || lasso || event.pointerType !== "pen" || event.button !== 0) return
    const target = event.target as Element
    const card = target.closest(".react-flow__node")
    const onCard = !!card && !card.classList.contains("selected") && !target.closest(".nodrag")
    if (!onCard && !target.classList.contains("react-flow__pane")) return
    // Stops the pen's compatibility mousedown, which would also start React Flow's pan
    event.preventDefault()
    startDraw(event)
    trackPointer(onDrawPointerMove, (cancelled) => {
      if (cancelled) { cancelDraw(); return }
      const stroke = !isTap(drawPointsRef.current)
      finishDraw()
      if (!onCard || !stroke) return
      // The click that ends the stroke must not select the card it was drawn on
      const swallow = (click: MouseEvent) => click.stopPropagation()
      window.addEventListener("click", swallow, { capture: true, once: true })
      setTimeout(() => window.removeEventListener("click", swallow, { capture: true }))
    })
  }, [readOnly, lasso, startDraw, onDrawPointerMove, finishDraw, cancelDraw])
  const lassoOverlay = {
    onPointerDown: (event: ReactPointerEvent<HTMLDivElement>) => {
      event.currentTarget.setPointerCapture(event.pointerId)
      startDraw(event)
    },
    onPointerMove: onDrawPointerMove,
    onPointerUp: finishDraw,
    onPointerCancel: cancelDraw,
  }
  const preview = drawPreview && drawPreview.points.length > 1 ? `M ${drawPreview.points.map((p) => `${p.x - drawPreview.left} ${p.y - drawPreview.top}`).join(" L ")}` : null
  return { lasso, setLasso, preview, onPanePointerDown, lassoOverlay }
}
