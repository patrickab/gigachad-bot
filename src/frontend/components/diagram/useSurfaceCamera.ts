// The camera of a diagram drawn with React Flow: it frames the first view and makes every move but the drag, which is React Flow's.
// New nodes alone never move it once the first view has settled.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FocusEvent, type KeyboardEvent, type RefObject } from "react"
import type { Edge, Node, ReactFlowInstance, Viewport } from "@xyflow/react"
import { absolutePositions, FALLBACK_SIZE } from "@/components/diagram/nestedNodes"
import { useCameraGestures } from "@/hooks/useCameraGestures"
import { useElementSize } from "@/hooks/useElementSize"
import { useViewportReframe } from "@/hooks/useViewportReframe"
import type { Point, Rect } from "@/lib/domain/edgeRouting"
import { zoomOffsetCamera, type ViewportSize } from "@/lib/domain/viewport"
import { prefersReducedMotion } from "@/lib/utils"

/** The zoom range at a host scale of 1. */
export const MIN_ZOOM = 0.1
export const MAX_ZOOM = 2
const MIN_READABLE_ZOOM = 0.8

/** Kept free between the box's edge and what is framed or brought into view. */
const VIEW_MARGIN_PX = 24
const GLIDE_MS = 180
/** A view counts as settled once no card was measured, or the box not resized, for this long. */
const SETTLE_MS = 120

const KEY_PAN_PX = 64
const ZOOM_STEP = 1.25

/** `fit` shows the whole graph; `readable-start` its top left, at a zoom that keeps cards readable. */
export type DiagramFraming = "fit" | "readable-start"

/** The cards' boxes in absolute flow coordinates, by id. */
function cardRects(nodes: readonly Node[]): Map<string, Rect> {
  const positionOf = absolutePositions(nodes)
  const pixels = (length: unknown) => typeof length === "number" ? length : undefined
  return new Map(nodes.map((node) => [node.id, {
    ...positionOf(node),
    width: pixels(node.style?.width) ?? node.measured?.width ?? FALLBACK_SIZE.width,
    height: pixels(node.style?.height) ?? node.measured?.height ?? FALLBACK_SIZE.height,
  }]))
}

/** The view that `framing` asks for; without a node, the origin at 100 %. */
function framedViewport(nodes: readonly Node[], box: ViewportSize, framing: DiagramFraming, hostScale: number): Viewport {
  if (nodes.length === 0) return { x: 0, y: 0, zoom: hostScale }
  const rects = [...cardRects(nodes).values()]
  const left = Math.min(...rects.map((rect) => rect.x))
  const top = Math.min(...rects.map((rect) => rect.y))
  const width = Math.max(...rects.map((rect) => rect.x + rect.width)) - left
  const height = Math.max(...rects.map((rect) => rect.y + rect.height)) - top
  const fittingZoom = Math.min((box.width - 2 * VIEW_MARGIN_PX) / width, (box.height - 2 * VIEW_MARGIN_PX) / height, hostScale)
  const lowestZoom = framing === "fit" ? MIN_ZOOM : MIN_READABLE_ZOOM
  const zoom = Math.max(fittingZoom, lowestZoom * hostScale)
  const centredX = (box.width - width * zoom) / 2
  const centredY = (box.height - height * zoom) / 2
  const offset = framing === "fit"
    ? { x: centredX, y: centredY }
    : { x: Math.max(VIEW_MARGIN_PX, centredX), y: VIEW_MARGIN_PX }
  return { x: offset.x - left * zoom, y: offset.y - top * zoom, zoom }
}

export const clampZoom = (zoom: number, hostScale = 1) => Math.min(MAX_ZOOM * hostScale, Math.max(MIN_ZOOM * hostScale, zoom))

/** React Flow's view as the shared camera hooks read and move it; only to be called once there is a `flow`. */
export function flowCamera<FlowNode extends Node, FlowEdge extends Edge>(flow: ReactFlowInstance<FlowNode, FlowEdge> | null) {
  return {
    read: () => {
      const { x, y, zoom } = flow!.getViewport()
      return { offset: { x, y }, scale: zoom }
    },
    move: (offset: Point, scale: number) => void flow!.setViewport({ ...offset, zoom: scale }),
  }
}

/** The nearest offset along one axis that shows a stretch of the graph; one longer than the box is shown from its start. */
function revealedOffset(offset: number, start: number, length: number, boxLength: number): number {
  const isVisible = offset + start >= 0 && offset + start + length <= boxLength
  if (isVisible) return offset
  const lowest = VIEW_MARGIN_PX - start
  const highest = boxLength - VIEW_MARGIN_PX - start - length
  return Math.max(lowest, Math.min(highest, offset))
}

const glideMs = () => prefersReducedMotion() ? 0 : GLIDE_MS

/**
 * Frames the graph once its box has a size and there is a card, then moves only as asked.
 *
 * - `firstViewport` is null until React Flow can mount with it: once the box has a size and, unless `showsEmpty`, a card
 * - `hostScale` is only given for a diagram embedded in a canvas, and keeps the view's centre through a resize
 * - `autoFit` shows the whole graph each time it turns true
 */
export function useSurfaceCamera<FlowNode extends Node, FlowEdge extends Edge>({ boxRef, nodes, showsEmpty, framing, autoFit, hostScale: givenHostScale }: {
  boxRef: RefObject<HTMLDivElement | null>
  nodes: readonly FlowNode[]
  showsEmpty: boolean
  framing: DiagramFraming
  autoFit: boolean
  hostScale: number | undefined
}) {
  const hostScale = givenHostScale ?? 1
  const [flow, setFlow] = useState<ReactFlowInstance<FlowNode, FlowEdge> | null>(null)
  const boxSize = useElementSize(boxRef)
  const [firstViewport, setFirstViewport] = useState<Viewport | null>(null)
  const hasCards = nodes.length > 0
  const canMount = boxSize.width > 0 && boxSize.height > 0 && (hasCards || showsEmpty)
  if (firstViewport === null && canMount) setFirstViewport(framedViewport(nodes, boxSize, framing, hostScale))

  const latestRef = useRef({ nodes, framing, hostScale })
  useLayoutEffect(() => { latestRef.current = { nodes, framing, hostScale } }, [nodes, framing, hostScale])

  // Ends once the user moves or presses an empty canvas: a card drawn there stays under the pen
  const awaitsFirstCardsRef = useRef(true)
  const isSettlingRef = useRef(framing === "fit")
  const settleTimerRef = useRef<number | undefined>(undefined)
  const endFirstFraming = useCallback(() => {
    awaitsFirstCardsRef.current = false
    isSettlingRef.current = false
    window.clearTimeout(settleTimerRef.current)
  }, [])
  useEffect(() => () => window.clearTimeout(settleTimerRef.current), [])

  const { read, move } = flowCamera(flow)
  const { stop: stopGlide, rescaleGlide } = useCameraGestures(boxRef, {
    isEnabled: flow !== null,
    read,
    move,
    clampScale: (zoom) => clampZoom(zoom, hostScale),
    onTakeCamera: endFirstFraming,
  })
  /** For every move that is not a gesture's: a zoom still gliding would pull the view away again. */
  const takeCamera = useCallback(() => {
    endFirstFraming()
    stopGlide()
  }, [endFirstFraming, stopGlide])

  const frame = useCallback((nextFraming: DiagramFraming, duration: number) => {
    const box = boxRef.current
    const { nodes, hostScale } = latestRef.current
    const isBoxVisible = !!box && box.clientWidth > 0 && box.clientHeight > 0
    if (!flow || !isBoxVisible || nodes.length === 0) return
    void flow.setViewport(framedViewport(nodes, { width: box.clientWidth, height: box.clientHeight }, nextFraming, hostScale), { duration })
  }, [flow, boxRef])

  // Cards can grow to their text once they are measured, which would leave the first view cropped
  const handleMeasured = useCallback(() => {
    if (!isSettlingRef.current) return
    window.clearTimeout(settleTimerRef.current)
    settleTimerRef.current = window.setTimeout(() => {
      isSettlingRef.current = false
      frame("fit", 0)
    }, SETTLE_MS)
  }, [frame])
  useEffect(() => {
    if (!flow || !hasCards) return
    if (awaitsFirstCardsRef.current) frame(latestRef.current.framing, 0)
    awaitsFirstCardsRef.current = false
    handleMeasured()
  }, [flow, hasCards, frame, handleMeasured])

  const fitAll = useCallback(() => {
    // Without a card, the first ones are still to be framed
    if (latestRef.current.nodes.length === 0) return
    takeCamera()
    frame("fit", glideMs())
  }, [takeCamera, frame])

  useEffect(() => {
    const box = boxRef.current
    if (!autoFit || !box) return
    let resizeEndTimer: number | undefined
    // Reports the present size first, so it fits also when the host does not resize the box
    const observer = new ResizeObserver(() => {
      fitAll()
      window.clearTimeout(resizeEndTimer)
      resizeEndTimer = window.setTimeout(() => observer.disconnect(), SETTLE_MS)
    })
    observer.observe(box)
    return () => {
      observer.disconnect()
      window.clearTimeout(resizeEndTimer)
    }
  }, [autoFit, boxRef, fitAll])

  /** Brings a stretch of the diagram into view, given in screen pixels from the diagram's origin. */
  const revealStretch = useCallback((stretch: Rect) => {
    const box = boxRef.current
    if (!flow || !box) return
    takeCamera()
    const { x, y, zoom } = flow.getViewport()
    const revealedX = revealedOffset(x, stretch.x, stretch.width, box.clientWidth)
    const revealedY = revealedOffset(y, stretch.y, stretch.height, box.clientHeight)
    if (revealedX === x && revealedY === y) return
    // The default glide zooms out and in again: a next reveal in the middle of it would keep the zoom it finds
    void flow.setViewport({ x: revealedX, y: revealedY, zoom }, { duration: glideMs(), interpolate: "linear" })
  }, [flow, boxRef, takeCamera])
  /** The card asked for before React Flow was ready. */
  const earlyRevealRef = useRef<{ cardId: string, part?: ViewportSize } | null>(null)
  const reveal = useCallback((cardId: string, part?: ViewportSize) => {
    if (!flow) {
      earlyRevealRef.current = { cardId, part }
      return
    }
    const rect = cardRects(latestRef.current.nodes).get(cardId)
    if (!rect) return
    const { zoom } = flow.getViewport()
    const { width, height } = part ?? rect
    revealStretch({ x: rect.x * zoom, y: rect.y * zoom, width: width * zoom, height: height * zoom })
  }, [flow, revealStretch])
  // Below the effect of the first framing, which would undo it
  useEffect(() => {
    const early = earlyRevealRef.current
    if (!flow || !early) return
    earlyRevealRef.current = null
    reveal(early.cardId, early.part)
  }, [flow, reveal])

  const afterResize = useCallback((moveCamera: () => void) => {
    const box = boxRef.current
    if (!box) return () => {}
    // A new observer reports once after the next layout, and after the older ones: those that size the box and carry the view over
    const observer = new ResizeObserver(() => {
      observer.disconnect()
      moveCamera()
    })
    observer.observe(box)
    return () => observer.disconnect()
  }, [boxRef])

  // React Flow would misplace a nested card, and undoes the browser's own scrolling
  const handleFocus = (event: FocusEvent<HTMLElement>) => {
    const { target } = event
    const isTextField = target.matches("input, textarea")
    const cardId = target.closest<HTMLElement>(".react-flow__node")?.dataset.id
    // A text field in a card may be focused by a press, which must not move the card under the pointer
    const isCardFocusedByKeyboard = cardId !== undefined && !isTextField && target.matches(":focus-visible")
    if (isCardFocusedByKeyboard) reveal(cardId)

    const isLabelInput = isTextField && target.closest(".react-flow__edgelabel-renderer") !== null
    const origin = target.closest(".react-flow__viewport")?.getBoundingClientRect()
    if (!isLabelInput || !origin) return
    const { left, top, width, height } = target.getBoundingClientRect()
    revealStretch({ x: left - origin.left, y: top - origin.top, width, height })
  }

  /** Set while a change that moves cards is under way; its `card` is the one to keep at its spot, if any. */
  const pendingHoldRef = useRef<{ card: { id: string, rect: Rect } | null } | null>(null)
  const hold = useCallback((cardId: string | null) => {
    takeCamera()
    const rect = cardId === null ? undefined : cardRects(latestRef.current.nodes).get(cardId)
    pendingHoldRef.current = { card: cardId !== null && rect ? { id: cardId, rect } : null }
  }, [takeCamera])
  // Not in a layout effect: React Flow takes over new nodes in an effect too, so both show in the same frame
  useEffect(() => {
    const pending = pendingHoldRef.current
    // Without a card there is nothing to frame: the hold stays pending until some arrive
    if (!pending || !flow || nodes.length === 0) return
    pendingHoldRef.current = null
    const before = pending.card?.rect
    const after = pending.card ? cardRects(nodes).get(pending.card.id) : undefined
    if (!before || !after) {
      frame(latestRef.current.framing, 0)
      return
    }
    const { x, y, zoom } = flow.getViewport()
    void flow.setViewport({ x: x + (before.x - after.x) * zoom, y: y + (before.y - after.y) * zoom, zoom })
  }, [nodes, flow, frame])

  const panBy = useCallback((delta: Point) => {
    if (!flow) return
    takeCamera()
    const { x, y, zoom } = flow.getViewport()
    void flow.setViewport({ x: x - delta.x, y: y - delta.y, zoom })
  }, [flow, takeCamera])
  const stepZoom = useCallback((factor: number) => {
    const box = boxRef.current
    if (!flow || !box) return
    takeCamera()
    const { x, y, zoom } = flow.getViewport()
    const nextZoom = clampZoom(zoom * factor, latestRef.current.hostScale)
    const zoomed = zoomOffsetCamera({ x, y, scale: zoom }, nextZoom, { x: box.clientWidth / 2, y: box.clientHeight / 2 })
    void flow.setViewport({ x: zoomed.x, y: zoomed.y, zoom: nextZoom }, { duration: glideMs() })
  }, [flow, boxRef, takeCamera])
  const zoomIn = useCallback(() => stepZoom(ZOOM_STEP), [stepZoom])
  const zoomOut = useCallback(() => stepZoom(1 / ZOOM_STEP), [stepZoom])

  useViewportReframe(boxRef, {
    hostScale,
    ready: flow !== null && givenHostScale !== undefined,
    read,
    write: (offset, scale) => {
      rescaleGlide(scale / read().scale)
      move(offset, scale)
    },
  })

  const handleKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const isOnSurfaceItself = event.target === event.currentTarget
    if (!isOnSurfaceItself || event.ctrlKey || event.metaKey || event.altKey) return
    const moveByKey: Record<string, () => void> = {
      ArrowLeft: () => panBy({ x: -KEY_PAN_PX, y: 0 }),
      ArrowRight: () => panBy({ x: KEY_PAN_PX, y: 0 }),
      ArrowUp: () => panBy({ x: 0, y: -KEY_PAN_PX }),
      ArrowDown: () => panBy({ x: 0, y: KEY_PAN_PX }),
      "+": zoomIn, "=": zoomIn, "-": zoomOut, "0": fitAll,
    }
    const move = moveByKey[event.key]
    if (!move) return
    event.preventDefault()
    move()
  }

  const commands = useMemo(() => ({ fitAll, reveal, hold, afterResize }), [fitAll, reveal, hold, afterResize])
  return { flow, setFlow, firstViewport, commands, zoomIn, zoomOut, handleKeyDown, handleFocus, handleMeasured, takeCamera }
}
