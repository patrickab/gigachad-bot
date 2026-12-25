"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type RefObject } from "react"
import { flushSync } from "react-dom"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { useViewportReframe } from "@/hooks/useViewportReframe"
import { useWheelGestures } from "@/hooks/useWheelGestures"
import { inOwnAttachment } from "@/features/editor/canvas/attachments/canvasTransfer"
import { cameraToOffset, offsetToCamera, zoomCamera, type ZoomAnchor } from "@/lib/domain/viewport"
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
const ZOOM_GLIDE_MS = 60 // time constant of the glide to a wheel zoom's target
const COAST_MS = 260 // time constant of a released pan slowing down
const COAST_MIN_SPEED = 0.03 // px per ms, a slower pan stops
const COAST_FLICK_MS = 80 // a pan released later than this after its last move was held still: no coasting
const FRAME_MS = 1000 / 60

const prefersReducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false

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
 * - A wheel zoom glides to its target and a flicked pan coasts to a stop, both instant with reduced motion
 * - Any new gesture takes over from a glide or coast still running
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

  // Camera motion that outlives its gesture: a wheel zoom gliding to `zoom.target` around the point `zoom.at`, a released pan coasting at `coast` px per ms
  const motion = useRef<{ frame: number; last: number; zoom: { target: number; at: Point } | null; coast: Point | null }>({ frame: 0, last: 0, zoom: null, coast: null })

  /** A camera that belongs to a new layout anyway: the first view, a resize, the host's zoom. */
  const setCamera = useCallback((nextOffset: Point, nextScale: number) => {
    // A zoom still gliding ends at the same zoom of the canvas's own
    if (motion.current.zoom) motion.current.zoom.target *= nextScale / scaleRef.current
    scaleRef.current = nextScale
    offsetRef.current = nextOffset
    settle()
  }, [settle])

  // The canvas's own zoom is clamped; its host's zoom rides on top of it.
  const clampScale = (next: number) => Math.min(MAX_SCALE * hostScaleRef.current, Math.max(MIN_SCALE * hostScaleRef.current, next))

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

  const stopMotion = useCallback(() => {
    cancelAnimationFrame(motion.current.frame)
    motion.current = { frame: 0, last: 0, zoom: null, coast: null }
  }, [])
  useEffect(() => stopMotion, [stopMotion])

  const stepMotion = useCallback((elapsedMs: number) => {
    const el = containerRef.current
    const state = motion.current
    if (!el) return
    if (state.zoom) {
      const size = { width: el.clientWidth, height: el.clientHeight }
      const current = offsetToCamera(offsetRef.current, scaleRef.current, size)
      const remaining = state.zoom.target / current.scale
      const factor = Math.abs(Math.log(remaining)) < 0.004 ? remaining : remaining ** (1 - Math.exp(-elapsedMs / ZOOM_GLIDE_MS))
      const camera = zoomCamera(current, factor, size, zoomAnchor, state.zoom.at)
      moveCamera(cameraToOffset(camera, size), camera.scale)
      if (factor === remaining) state.zoom = null
    }
    if (state.coast) {
      moveCamera({ x: offsetRef.current.x + state.coast.x * elapsedMs, y: offsetRef.current.y + state.coast.y * elapsedMs })
      const slowed = Math.exp(-elapsedMs / COAST_MS)
      state.coast = { x: state.coast.x * slowed, y: state.coast.y * slowed }
      if (Math.hypot(state.coast.x, state.coast.y) < COAST_MIN_SPEED) state.coast = null
    }
  }, [containerRef, zoomAnchor, moveCamera])

  const runMotion = useCallback(() => {
    const state = motion.current
    if (state.frame) return
    const frame = () => {
      const now = performance.now()
      stepMotion(Math.min(Math.max(now - state.last, 1), 3 * FRAME_MS))
      state.last = now
      state.frame = state.zoom || state.coast ? requestAnimationFrame(frame) : 0
    }
    state.last = performance.now()
    state.frame = requestAnimationFrame(frame)
  }, [stepMotion])

  const isNested = useCallback((target: Element) => !!containerRef.current && inOwnAttachment(target, containerRef.current), [containerRef])
  const wheelPan = useCallback((delta: Point) => {
    stopMotion()
    moveCamera({ x: offsetRef.current.x - delta.x, y: offsetRef.current.y - delta.y })
  }, [stopMotion, moveCamera])
  const wheelZoom = useCallback((factor: number, at: Point) => {
    // Steps of one spin add up on the target, the camera glides after it
    motion.current.coast = null
    motion.current.zoom = { target: clampScale((motion.current.zoom?.target ?? scaleRef.current) * factor), at }
    if (prefersReducedMotion()) {
      stepMotion(Infinity)
      return
    }
    // The first step lands with the event, so the zoom answers at once
    if (!motion.current.frame) stepMotion(FRAME_MS)
    runMotion()
  }, [stepMotion, runMotion])
  useWheelGestures(containerRef, { ignoreTarget: isNested, onPan: wheelPan, onZoom: wheelZoom })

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

  // Two-finger touch: pinch-zoom + pan. Fingers that land in a nested window belong to
  // that window's pinch/pan, not ours.
  useTwoFingerGesture(containerRef, {
    ignoreTarget: (target) => target instanceof Element && isNested(target),
    begin: () => {
      stopMotion()
      return { scale: scaleRef.current, ox: offsetRef.current.x, oy: offsetRef.current.y }
    },
    update: (t, { ratio, cx, cy, mx, my }) => {
      const el = containerRef.current
      if (!el) return
      const size = { width: el.clientWidth, height: el.clientHeight }
      const nextScale = clampScale(t.scale * ratio)
      const current = offsetToCamera({ x: t.ox, y: t.oy }, t.scale, size)
      const camera = zoomCamera(current, nextScale / t.scale, size, zoomAnchor, { x: cx, y: cy })
      const zoomed = cameraToOffset(camera, size)
      moveCamera({ x: zoomed.x + mx - cx, y: zoomed.y + my - cy }, camera.scale)
    },
  })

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
  const panStart = useRef({ x: 0, y: 0, ox: 0, oy: 0 })
  // The pan's last pointer sample and its smoothed speed in px per ms, for the coast after release
  const panPace = useRef({ x: 0, y: 0, at: 0, speed: { x: 0, y: 0 } })

  const startPan = useCallback((e: ReactPointerEvent) => {
    e.preventDefault()
    stopMotion()
    setIsPanning(true)
    panStart.current = { x: e.clientX, y: e.clientY, ox: offsetRef.current.x, oy: offsetRef.current.y }
    panPace.current = { x: e.clientX, y: e.clientY, at: performance.now(), speed: { x: 0, y: 0 } }
    ;(e.target as Element).setPointerCapture(e.pointerId)
  }, [stopMotion])

  const movePan = useCallback((e: ReactPointerEvent) => {
    if (!isPanning) return
    const pace = panPace.current
    const now = performance.now()
    const elapsed = Math.max(now - pace.at, 1)
    const speed = { x: 0.6 * (e.clientX - pace.x) / elapsed + 0.4 * pace.speed.x, y: 0.6 * (e.clientY - pace.y) / elapsed + 0.4 * pace.speed.y }
    panPace.current = { x: e.clientX, y: e.clientY, at: now, speed }
    moveCamera({ x: panStart.current.ox + e.clientX - panStart.current.x, y: panStart.current.oy + e.clientY - panStart.current.y })
  }, [isPanning, moveCamera])

  const endPan = useCallback(() => {
    setIsPanning((wasPanning) => {
      const { at, speed } = panPace.current
      if (wasPanning && performance.now() - at < COAST_FLICK_MS && Math.hypot(speed.x, speed.y) > COAST_MIN_SPEED && !prefersReducedMotion()) {
        motion.current.coast = speed
        runMotion()
      }
      return false
    })
  }, [runMotion])

  return { scale: laidOut.scale, offset: laidOut.offset, liveCamera, inkLayerRef, windowLayerRef, scaleRef, offsetRef, screenToCanvas, pointAtCenter, isPanning, startPan, movePan, endPan }
}
