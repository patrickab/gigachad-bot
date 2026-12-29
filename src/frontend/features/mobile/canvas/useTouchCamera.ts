// Moves the camera of a read-only phone surface by touch: one finger pans, two zoom about their centre. A tap still reaches what
// lies on the surface, a pan ending there does not. The caller keeps the camera.
"use client"

import { useRef, type MouseEvent, type PointerEvent, type RefObject } from "react"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { zoomOffsetCamera, type OffsetCamera } from "@/lib/domain/viewport"

const PAN_THRESHOLD_PX = 8

interface Pan { pointerId: number; startX: number; startY: number; camera: OffsetCamera; isMoving: boolean }

interface TouchCameraOptions {
  /** Null until the surface is fitted: gestures do nothing. */
  camera: OffsetCamera | null
  setCamera: (camera: OffsetCamera) => void
  clampScale: (scale: number) => number
}

/** Answers the event handlers of the surface in `surfaceRef`. */
export function useTouchCamera(surfaceRef: RefObject<HTMLElement | null>, { camera, setCamera, clampScale }: TouchCameraOptions) {
  const panRef = useRef<Pan | null>(null)
  const touchIds = useRef(new Set<number>())
  const wasMoved = useRef(false)

  useTwoFingerGesture(surfaceRef, {
    begin: () => camera,
    update: (start, { ratio, cx, cy, mx, my }) => {
      if (!start) return
      wasMoved.current = true
      setCamera(zoomOffsetCamera(start, clampScale(start.scale * ratio), { x: cx, y: cy }, { x: mx, y: my }))
    },
  })

  const beginPan = (event: PointerEvent) => {
    panRef.current = camera && { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, camera, isMoving: false }
  }

  const onPointerDown = (event: PointerEvent) => {
    if (event.pointerType === "touch") touchIds.current.add(event.pointerId)
    // A palm resting beside the pen must not pan once the pen lifts
    else touchIds.current.clear()
    wasMoved.current = false
    panRef.current = null
    const isSingleFinger = touchIds.current.size <= 1
    if (event.isPrimary && isSingleFinger) beginPan(event)
  }

  const onPointerMove = (event: PointerEvent) => {
    const isLastFinger = touchIds.current.size === 1 && touchIds.current.has(event.pointerId)
    // The finger left on the surface after a pinch goes on panning
    if (!panRef.current && isLastFinger) beginPan(event)
    const pan = panRef.current
    if (!pan || pan.pointerId !== event.pointerId) return
    const deltaX = event.clientX - pan.startX
    const deltaY = event.clientY - pan.startY
    if (!pan.isMoving && Math.hypot(deltaX, deltaY) < PAN_THRESHOLD_PX) return
    if (!pan.isMoving) {
      // Captured only once moving, so that a tap still reaches its target
      pan.isMoving = true
      wasMoved.current = true
      event.currentTarget.setPointerCapture(event.pointerId)
    }
    setCamera({ ...pan.camera, x: pan.camera.x + deltaX, y: pan.camera.y + deltaY })
  }

  const onPointerEnd = (event: PointerEvent) => {
    touchIds.current.delete(event.pointerId)
    if (panRef.current?.pointerId === event.pointerId) panRef.current = null
  }

  const onClickCapture = (event: MouseEvent) => {
    if (!wasMoved.current) return
    event.preventDefault()
    event.stopPropagation()
  }

  return { onPointerDown, onPointerMove, onPointerUp: onPointerEnd, onPointerCancel: onPointerEnd, onClickCapture }
}
