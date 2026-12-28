// The one camera of every diagram drawn with React Flow. React Flow keeps the viewport and pans by
// drag; this frames the first view and does every other move: wheel, pinch, keys, buttons, the
// surface's handle, and the resizes and zooms of a canvas the diagram is embedded in.
// - Cards are measured by the size their node declares, so a view can be computed before React Flow has rendered
// - The camera moves only on request once the first view has settled: new nodes alone never move it
// - A hit of the find bar outside the view is glided to
// - What takes the focus out of sight is brought into view here: React Flow would misplace a nested card, and the browser's
//   own scrolling is undone by React Flow
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FocusEvent, type KeyboardEvent, type RefObject } from "react"
import type { Edge, Node, ReactFlowInstance, Viewport } from "@xyflow/react"
import { FALLBACK_SIZE } from "@/components/diagram/nestedNodes"
import { useElementSize } from "@/hooks/useElementSize"
import { useEventListener } from "@/hooks/useEventListener"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { useViewportReframe } from "@/hooks/useViewportReframe"
import { useWheelGestures } from "@/hooks/useWheelGestures"
import type { Point, Rect } from "@/lib/domain/edgeRouting"
import type { ViewportSize } from "@/lib/domain/viewport"
import { CAMERA_REVEAL_EVENT } from "@/lib/findInPage"

/** The zoom range at a host scale of 1; a surface's limits are these times its `hostScale`. */
export const MIN_ZOOM = 0.1
export const MAX_ZOOM = 2
/** The `readable-start` view goes no smaller, so its cards can be read; what does not fit is a pan away. */
const MIN_READABLE_ZOOM = 0.8

/** Screen pixels kept free between the box's edge and what is framed or brought into view. */
const VIEW_MARGIN_PX = 24
const GLIDE_MS = 180
/** The first view counts as settled once no card was measured for this long. */
const SETTLE_MS = 120

const KEY_PAN_PX = 64
const ZOOM_STEP = 1.25

/** `fit` shows the whole graph; `readable-start` its top left, at a zoom that keeps cards readable. */
export type DiagramFraming = "fit" | "readable-start"

/** The cards' boxes in absolute flow coordinates, by id. */
function cardRects(nodes: readonly Node[]): Map<string, Rect> {
  const byId = new Map(nodes.map((node) => [node.id, node]))
  const absolute = (node: Node): Point => {
    const parent = node.parentId ? byId.get(node.parentId) : undefined
    if (!parent) return node.position
    const origin = absolute(parent)
    return { x: origin.x + node.position.x, y: origin.y + node.position.y }
  }
  const pixels = (length: unknown) => typeof length === "number" ? length : undefined
  return new Map(nodes.map((node) => [node.id, {
    ...absolute(node),
    width: pixels(node.style?.width) ?? node.measured?.width ?? FALLBACK_SIZE.width,
    height: pixels(node.style?.height) ?? node.measured?.height ?? FALLBACK_SIZE.height,
  }]))
}

/** The view of the whole graph that `framing` asks for; without a node, the origin at 100 %. */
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

/** The viewport at another zoom that keeps what lies at `anchor`, a point of the box, in place. */
function zoomedAt(viewport: Viewport, zoom: number, anchor: Point): Viewport {
  const ratio = zoom / viewport.zoom
  return { x: anchor.x - (anchor.x - viewport.x) * ratio, y: anchor.y - (anchor.y - viewport.y) * ratio, zoom }
}

/** The nearest offset along one axis that shows a stretch of the graph; one longer than the box is shown from its start. */
function revealedOffset(offset: number, start: number, length: number, boxLength: number): number {
  const isVisible = offset + start >= 0 && offset + start + length <= boxLength
  if (isVisible) return offset
  const lowest = VIEW_MARGIN_PX - start
  const highest = boxLength - VIEW_MARGIN_PX - start - length
  return Math.max(lowest, Math.min(highest, offset))
}

const glideMs = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? 0 : GLIDE_MS

/**
 * Frames the graph once its box has a size and there is a card, then moves only as asked.
 *
 * - `firstViewport` is null until React Flow can mount with it: once the box has a size and, unless `showsEmpty`, a card
 * - The first cards on a canvas shown empty are framed too, unless the user moved or pressed it before: a card drawn there stays under the pen
 * - `hostScale` is only given for a diagram embedded in a canvas. That canvas resizes the box as it zooms, so the
 *   view then keeps its centre through a resize; on any other surface a resized box leaves the camera alone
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

  // Read by callbacks that must stay the same across renders
  const latestRef = useRef({ nodes, framing, hostScale })
  useLayoutEffect(() => { latestRef.current = { nodes, framing, hostScale } }, [nodes, framing, hostScale])

  const awaitsFirstCardsRef = useRef(true)
  const isSettlingRef = useRef(framing === "fit")
  const settleTimerRef = useRef<number | undefined>(undefined)
  const takeCamera = useCallback(() => {
    awaitsFirstCardsRef.current = false
    isSettlingRef.current = false
    window.clearTimeout(settleTimerRef.current)
  }, [])
  useEffect(() => () => window.clearTimeout(settleTimerRef.current), [])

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
    // An `autoFit` before the first cards must not keep them from being framed
    if (latestRef.current.nodes.length === 0) return
    takeCamera()
    frame("fit", glideMs())
  }, [takeCamera, frame])

  useEffect(() => {
    if (!autoFit) return
    // Two frames: the host's new size has to be laid out, and the resize carried over, before the fit
    let request = requestAnimationFrame(() => { request = requestAnimationFrame(fitAll) })
    return () => cancelAnimationFrame(request)
  }, [autoFit, fitAll])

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
    if (!box || typeof ResizeObserver === "undefined") return () => {}
    // A new observer reports once after the next layout, and after the older ones: those that size the box and carry the view over
    const observer = new ResizeObserver(() => {
      observer.disconnect()
      moveCamera()
    })
    observer.observe(box)
    return () => observer.disconnect()
  }, [boxRef])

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

  /** Set while a change that moves cards is under way: the card to keep at its spot and where it was, null when there is none. */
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
  const withinLimits = useCallback((zoom: number) => {
    const { hostScale } = latestRef.current
    return Math.min(MAX_ZOOM * hostScale, Math.max(MIN_ZOOM * hostScale, zoom))
  }, [])
  const zoomBy = useCallback((factor: number, anchor: Point, duration = 0) => {
    if (!flow) return
    takeCamera()
    const viewport = flow.getViewport()
    void flow.setViewport(zoomedAt(viewport, withinLimits(viewport.zoom * factor), anchor), { duration })
  }, [flow, takeCamera, withinLimits])
  const stepZoom = useCallback((factor: number) => {
    const box = boxRef.current
    if (box) zoomBy(factor, { x: box.clientWidth / 2, y: box.clientHeight / 2 }, glideMs())
  }, [boxRef, zoomBy])
  const zoomIn = useCallback(() => stepZoom(ZOOM_STEP), [stepZoom])
  const zoomOut = useCallback(() => stepZoom(1 / ZOOM_STEP), [stepZoom])

  useEventListener(boxRef, CAMERA_REVEAL_EVENT, (event) => {
    if (!flow) return
    event.preventDefault()
    const { x: shiftX, y: shiftY } = event.detail
    const isInView = shiftX === 0 && shiftY === 0
    if (!isInView) takeCamera()
    const { x, y, zoom } = flow.getViewport()
    void flow.setViewport({ x: x + shiftX, y: y + shiftY, zoom }, { duration: isInView ? 0 : glideMs(), interpolate: "linear" })
  })

  useWheelGestures(boxRef, { isEnabled: flow !== null, onPan: panBy, onZoom: zoomBy })
  useTwoFingerGesture(boxRef, {
    enabled: flow !== null,
    begin: () => { takeCamera(); return flow!.getViewport() },
    update: (start, { ratio, cx, cy, mx, my }) => {
      const zoomed = zoomedAt(start, withinLimits(start.zoom * ratio), { x: cx, y: cy })
      void flow!.setViewport({ ...zoomed, x: zoomed.x + mx - cx, y: zoomed.y + my - cy })
    },
  })
  useViewportReframe(boxRef, {
    hostScale,
    ready: flow !== null && givenHostScale !== undefined,
    read: () => {
      const { x, y, zoom } = flow!.getViewport()
      return { offset: { x, y }, scale: zoom }
    },
    write: (offset, scale) => void flow!.setViewport({ ...offset, zoom: scale }),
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
