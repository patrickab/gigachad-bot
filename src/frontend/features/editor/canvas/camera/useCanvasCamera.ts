"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type RefObject } from "react"
import { flushSync } from "react-dom"
import { useCameraGestures } from "@/hooks/useCameraGestures"
import { useViewportReframe } from "@/hooks/useViewportReframe"
import { inOwnAttachment } from "@/features/editor/canvas/attachments/canvasTransfer"
import { cameraToOffset, offsetToCamera, type ZoomAnchor } from "@/lib/domain/viewport"
import type { Point } from "@/lib/domain/edgeRouting"
import { createLiveCamera } from "./liveCamera"

const MIN_SCALE = 0.15
const MAX_SCALE = 3
const SETTLE_MS = 250 // the canvas is laid out anew this long after the camera stopped moving
// Stretched further than this, what was drawn at the last layout gets blurry, or its far side too large
const MIN_STRETCH = 0.5
const MAX_STRETCH = 2
/** How far the ink is drawn beyond each edge of the view, in screen px at the last layout. */
export const INK_MARGIN = 1000

interface CanvasCameraOptions {
  /** Legacy saved viewport, restored once on mount; camera movement stays device-local afterwards. */
  viewport?: { scale: number; centerX: number; centerY: number }
  /** Effective zoom of the canvas embedding this one (1 at the top level). */
  hostScale: number
  /** Nesting depth: nested canvases zoom around their center instead of the cursor. */
  depth: number
}

/**
 * Pan/zoom state of one canvas. `scale` is the effective on-screen scale: the canvas's own zoom
 * times its host's.
 *
 * - While the camera moves nothing renders: the layers of `inkLayerRef` and `windowLayerRef` are moved and stretched as
 *   finished pictures. `scale` and `offset` are what they were last laid out for, and follow once the camera has settled
 * - `scaleRef`, `offsetRef` and `liveCamera` always hold the camera as shown: read those in a gesture
 * - A press first settles the camera, since a nested canvas measures itself on screen
 * - Wheel, pinch, glide and coasting are those of `useCameraGestures`
 */
export function useCanvasCamera(containerRef: RefObject<HTMLDivElement | null>, { viewport, hostScale, depth }: CanvasCameraOptions) {
  const zoomAnchor: ZoomAnchor = depth > 0 ? "viewport-center" : "cursor"
  // offset is derived once the container mounts; fall back to a reasonable default
  const [laidOut, setLaidOut] = useState(() => ({ offset: { x: 40, y: 40 }, scale: (viewport?.scale ?? 0.5) * hostScale }))
  const [liveCamera] = useState(() => createLiveCamera({ ...laidOut, isMoving: false }))
  const laidOutRef = useRef(laidOut)
  const scaleRef = useRef(laidOut.scale)
  const offsetRef = useRef(laidOut.offset)
  const hostScaleRef = useRef(hostScale)
  useLayoutEffect(() => { hostScaleRef.current = hostScale }, [hostScale])

  const inkLayerRef = useRef<SVGSVGElement>(null)
  const windowLayerRef = useRef<HTMLDivElement>(null)
  /** Moves the layers from where they are laid out to where the camera is. */
  const moveLayers = useCallback(() => {
    const { offset, scale } = laidOutRef.current
    const stretch = scaleRef.current / scale
    const x = offsetRef.current.x - offset.x * stretch
    const y = offsetRef.current.y - offset.y * stretch
    const isInPlace = stretch === 1 && x === 0 && y === 0
    for (const layer of [inkLayerRef.current, windowLayerRef.current]) {
      if (!layer) continue
      // Only while moving: either makes the layer a stacking context
      layer.style.transform = isInPlace ? "" : `translate(${x}px, ${y}px) scale(${stretch})`
      layer.style.willChange = isInPlace ? "" : "transform"
    }
  }, [])
  // With the new layout, in the same frame
  useLayoutEffect(() => {
    laidOutRef.current = laidOut
    moveLayers()
  }, [laidOut, moveLayers])

  const settleTimer = useRef<number | undefined>(undefined)
  const layOut = useCallback(() => setLaidOut({ offset: offsetRef.current, scale: scaleRef.current }), [])
  const settle = useCallback(() => {
    window.clearTimeout(settleTimer.current)
    layOut()
    liveCamera.set({ offset: offsetRef.current, scale: scaleRef.current, isMoving: false })
  }, [layOut, liveCamera])
  useEffect(() => () => window.clearTimeout(settleTimer.current), [])

  /** One step of a gesture or glide. */
  const moveCamera = useCallback((nextOffset: Point, nextScale = scaleRef.current) => {
    scaleRef.current = nextScale
    offsetRef.current = nextOffset
    liveCamera.set({ offset: nextOffset, scale: nextScale, isMoving: true })
    const el = containerRef.current
    const { offset, scale } = laidOutRef.current
    const stretch = nextScale / scale
    // Whether the drawn ink, margin included, still covers the view along one axis
    const isCovered = (length: number, from: number, to: number) => {
      const start = to - from * stretch
      return start <= INK_MARGIN * stretch && start + (length + INK_MARGIN) * stretch >= length
    }
    const isDrawn = !el || (isCovered(el.clientWidth, offset.x, nextOffset.x) && isCovered(el.clientHeight, offset.y, nextOffset.y))
    if (stretch < MIN_STRETCH || stretch > MAX_STRETCH || !isDrawn) layOut()
    moveLayers()
    window.clearTimeout(settleTimer.current)
    settleTimer.current = window.setTimeout(settle, SETTLE_MS)
  }, [containerRef, liveCamera, layOut, moveLayers, settle])

  // The canvas's own zoom is clamped; its host's zoom rides on top of it.
  const clampScale = (next: number) => Math.min(MAX_SCALE * hostScaleRef.current, Math.max(MIN_SCALE * hostScaleRef.current, next))
  const isNested = useCallback((target: Element) => !!containerRef.current && inOwnAttachment(target, containerRef.current), [containerRef])
  const { stop: stopMotion, rescaleGlide, startDrag, drag, endDrag } = useCameraGestures(containerRef, {
    read: () => ({ offset: offsetRef.current, scale: scaleRef.current }),
    move: moveCamera,
    clampScale,
    zoomAnchor,
    ignoreTarget: isNested,
  })

  /** A camera that belongs to a new layout anyway: the first view, a resize, the host's zoom. */
  const setCamera = useCallback((nextOffset: Point, nextScale: number) => {
    // A zoom still gliding ends at the same zoom of the canvas's own
    rescaleGlide(nextScale / scaleRef.current)
    scaleRef.current = nextScale
    offsetRef.current = nextOffset
    settle()
  }, [settle, rescaleGlide])

  // Restore a legacy viewport once on mount.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const camera = { scale: (viewport?.scale ?? 0.5) * hostScaleRef.current, centerX: viewport?.centerX ?? 0, centerY: viewport?.centerY ?? 0 }
    setCamera(cameraToOffset(camera, { width: el.clientWidth, height: el.clientHeight }), camera.scale)
  // Camera state is local after initialization.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Then keep the view centered across resizes (the browser window for a top-level canvas,
  // fullscreen or a resize drag for a nested one) and magnified with the host's zoom.
  // Called after the restore effect, so it records the frame the restore used.
  useViewportReframe(containerRef, {
    hostScale,
    ready: true,
    read: () => ({ offset: offsetRef.current, scale: scaleRef.current }),
    write: (nextOffset, nextScale) => setCamera(nextOffset, nextScale),
  })

  // Before anything below hears of the press
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const settleNow = () => {
      if (!liveCamera.get().isMoving) return
      stopMotion()
      flushSync(settle)
    }
    el.addEventListener("pointerdown", settleNow, true)
    return () => el.removeEventListener("pointerdown", settleNow, true)
  }, [containerRef, liveCamera, stopMotion, settle])

  // Client px to canvas units, inverting the current pan/zoom.
  const screenToCanvas = useCallback((clientX: number, clientY: number): [number, number] => {
    const el = containerRef.current
    if (!el) return [0, 0]
    const rect = el.getBoundingClientRect()
    return [(clientX - rect.left - offsetRef.current.x) / scaleRef.current, (clientY - rect.top - offsetRef.current.y) / scaleRef.current]
  }, [containerRef])

  // Top-left canvas position that centers a w-wide box of the given height/width aspect in the view.
  const pointAtCenter = useCallback((w: number, aspect: number) => {
    const el = containerRef.current
    const center = offsetToCamera(offsetRef.current, scaleRef.current, { width: el ? el.clientWidth : 800, height: el ? el.clientHeight : 600 })
    return { cx: center.centerX - w / 2, cy: center.centerY - (w * aspect) / 2 }
  }, [containerRef])

  // --- Pan (middle mouse, right mouse or space+drag) ---
  const [isPanning, setIsPanning] = useState(false)

  const startPan = useCallback((e: ReactPointerEvent) => {
    e.preventDefault()
    setIsPanning(true)
    startDrag(e)
    ;(e.target as Element).setPointerCapture(e.pointerId)
  }, [startDrag])

  const movePan = useCallback((e: ReactPointerEvent) => {
    if (isPanning) drag(e)
  }, [isPanning, drag])

  const endPan = useCallback(() => {
    if (isPanning) endDrag()
    setIsPanning(false)
  }, [isPanning, endDrag])

  return { scale: laidOut.scale, offset: laidOut.offset, liveCamera, inkLayerRef, windowLayerRef, scaleRef, offsetRef, screenToCanvas, pointAtCenter, isPanning, startPan, movePan, endPan }
}
