// How a hand moves the camera of a pannable, zoomable surface: the drawing canvas and the diagrams in messages.
// - Wheel, trackpad and two fingers are handled here; a drag is fed by its host, which knows what may start one
// - A wheel zoom glides to its target and a flicked drag coasts to a stop, both instant with reduced motion
// - Any new gesture takes over from a glide or coast still running
// - The camera itself stays with the host: `read` it, `move` it. Offsets are screen px of the world origin in the box
"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, type RefObject } from "react"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { useWheelGestures } from "@/hooks/useWheelGestures"
import type { Point } from "@/lib/domain/edgeRouting"
import { cameraToOffset, offsetToCamera, zoomCamera, type ZoomAnchor } from "@/lib/domain/viewport"

const ZOOM_GLIDE_MS = 60 // time constant of the glide to a wheel zoom's target
const COAST_MS = 260 // time constant of a released drag slowing down
const COAST_MIN_SPEED = 0.03 // px per ms, a slower drag stops
const COAST_FLICK_MS = 80 // a drag released later than this after its last move was held still: no coasting
const FRAME_MS = 1000 / 60

export const prefersReducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false

interface CameraGestureOptions {
  /** The camera as shown now. */
  read: () => { offset: Point; scale: number }
  /** One step of a gesture or glide. */
  move: (offset: Point, scale: number) => void
  clampScale: (scale: number) => number
  zoomAnchor?: ZoomAnchor
  /** Whether a target belongs to something nested, whose gestures are its own. Must be stable. */
  ignoreTarget?: (target: Element) => boolean
  /** Leaves a wheel without ctrl to the page around the surface. */
  isWheelZoomOnly?: boolean
}

export function useCameraGestures(boxRef: RefObject<HTMLElement | null>, options: CameraGestureOptions) {
  const optionsRef = useRef(options)
  useLayoutEffect(() => { optionsRef.current = options })

  // Camera motion that outlives its gesture: a wheel zoom gliding to `zoom.target` around the point `zoom.at`, a released drag coasting at `coast` px per ms
  const motion = useRef<{ frame: number; last: number; zoom: { target: number; at: Point } | null; coast: Point | null }>({ frame: 0, last: 0, zoom: null, coast: null })

  const stop = useCallback(() => {
    cancelAnimationFrame(motion.current.frame)
    motion.current = { frame: 0, last: 0, zoom: null, coast: null }
  }, [])
  useEffect(() => stop, [stop])

  const step = useCallback((elapsedMs: number) => {
    const box = boxRef.current
    const state = motion.current
    const { read, move, zoomAnchor = "cursor" } = optionsRef.current
    if (!box) return
    if (state.zoom) {
      const size = { width: box.clientWidth, height: box.clientHeight }
      const shown = read()
      const current = offsetToCamera(shown.offset, shown.scale, size)
      const remaining = state.zoom.target / current.scale
      const factor = Math.abs(Math.log(remaining)) < 0.004 ? remaining : remaining ** (1 - Math.exp(-elapsedMs / ZOOM_GLIDE_MS))
      const camera = zoomCamera(current, factor, size, zoomAnchor, state.zoom.at)
      move(cameraToOffset(camera, size), camera.scale)
      if (factor === remaining) state.zoom = null
    }
    if (state.coast) {
      const { offset, scale } = read()
      move({ x: offset.x + state.coast.x * elapsedMs, y: offset.y + state.coast.y * elapsedMs }, scale)
      const slowed = Math.exp(-elapsedMs / COAST_MS)
      state.coast = { x: state.coast.x * slowed, y: state.coast.y * slowed }
      if (Math.hypot(state.coast.x, state.coast.y) < COAST_MIN_SPEED) state.coast = null
    }
  }, [boxRef])

  const run = useCallback(() => {
    const state = motion.current
    if (state.frame) return
    const frame = () => {
      const now = performance.now()
      step(Math.min(Math.max(now - state.last, 1), 3 * FRAME_MS))
      state.last = now
      state.frame = state.zoom || state.coast ? requestAnimationFrame(frame) : 0
    }
    state.last = performance.now()
    state.frame = requestAnimationFrame(frame)
  }, [step])

  const ignoreTarget = useCallback((target: Element) => optionsRef.current.ignoreTarget?.(target) ?? false, [])
  const wheelPan = useCallback((delta: Point) => {
    stop()
    const { read, move } = optionsRef.current
    const { offset, scale } = read()
    move({ x: offset.x - delta.x, y: offset.y - delta.y }, scale)
  }, [stop])
  const wheelZoom = useCallback((factor: number, at: Point) => {
    const { read, clampScale } = optionsRef.current
    // Steps of one spin add up on the target, the camera glides after it
    motion.current.coast = null
    motion.current.zoom = { target: clampScale((motion.current.zoom?.target ?? read().scale) * factor), at }
    if (prefersReducedMotion()) {
      step(Infinity)
      return
    }
    // The first step lands with the event, so the zoom answers at once
    if (!motion.current.frame) step(FRAME_MS)
    run()
  }, [step, run])
  useWheelGestures(boxRef, { ignoreTarget, isZoomOnly: options.isWheelZoomOnly, onPan: wheelPan, onZoom: wheelZoom })

  // Fingers that land in something nested belong to its pinch, not to this one
  useTwoFingerGesture(boxRef, {
    ignoreTarget: (target) => target instanceof Element && ignoreTarget(target),
    begin: () => {
      stop()
      return options.read()
    },
    update: (start, { ratio, cx, cy, mx, my }) => {
      const box = boxRef.current
      if (!box) return
      const size = { width: box.clientWidth, height: box.clientHeight }
      const nextScale = options.clampScale(start.scale * ratio)
      const camera = zoomCamera(offsetToCamera(start.offset, start.scale, size), nextScale / start.scale, size, options.zoomAnchor ?? "cursor", { x: cx, y: cy })
      const zoomed = cameraToOffset(camera, size)
      options.move({ x: zoomed.x + mx - cx, y: zoomed.y + my - cy }, camera.scale)
    },
  })

  const dragStart = useRef({ x: 0, y: 0, offset: { x: 0, y: 0 } })
  // The drag's last pointer sample and its smoothed speed in px per ms, for the coast after release
  const dragPace = useRef({ x: 0, y: 0, at: 0, speed: { x: 0, y: 0 } })

  const startDrag = useCallback(({ clientX: x, clientY: y }: { clientX: number; clientY: number }) => {
    stop()
    dragStart.current = { x, y, offset: optionsRef.current.read().offset }
    dragPace.current = { x, y, at: performance.now(), speed: { x: 0, y: 0 } }
  }, [stop])
  const drag = useCallback(({ clientX: x, clientY: y }: { clientX: number; clientY: number }) => {
    const pace = dragPace.current
    const now = performance.now()
    const elapsed = Math.max(now - pace.at, 1)
    const speed = { x: 0.6 * (x - pace.x) / elapsed + 0.4 * pace.speed.x, y: 0.6 * (y - pace.y) / elapsed + 0.4 * pace.speed.y }
    dragPace.current = { x, y, at: now, speed }
    const { x: startX, y: startY, offset } = dragStart.current
    optionsRef.current.move({ x: offset.x + x - startX, y: offset.y + y - startY }, optionsRef.current.read().scale)
  }, [])
  const endDrag = useCallback(() => {
    const { at, speed } = dragPace.current
    const isFlick = performance.now() - at < COAST_FLICK_MS && Math.hypot(speed.x, speed.y) > COAST_MIN_SPEED
    if (!isFlick || prefersReducedMotion()) return
    motion.current.coast = speed
    run()
  }, [run])

  /** Lets a zoom still gliding end `factor` further, for a host that rescaled the camera under it. */
  const rescaleGlide = useCallback((factor: number) => {
    if (motion.current.zoom) motion.current.zoom.target *= factor
  }, [])

  return { stop, rescaleGlide, startDrag, drag, endDrag }
}
