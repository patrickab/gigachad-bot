// Keeps the centre of a pannable, zoomable view in place while its frame resizes, and magnifies the view with the canvas around it.
"use client"

import { useEffect, useEffectEvent, useLayoutEffect, useRef, type RefObject } from "react"
import type { Point } from "@/lib/domain/edgeRouting"
import { reframeCamera, type ViewportSize } from "@/lib/domain/viewport"

type Camera = { offset: Point; scale: number }

interface ReframeOptions {
  /** Effective zoom of the host embedding this viewport (1 at the top level). */
  hostScale: number
  /** Whether the camera can be read and written. */
  ready: boolean
  /** Current camera, null while there is none to carry over. */
  read: () => Camera | null
  /** `size` is the frame size the camera was computed for. */
  write: (offset: Point, scale: number, size: ViewportSize) => void
}

/** Rewrites the camera on a resize of the frame in `ref` and on a change of `hostScale`. */
export function useViewportReframe(ref: RefObject<HTMLElement | null>, { hostScale, ready, read, write }: ReframeOptions): void {
  const sizeRef = useRef<ViewportSize>({ width: 0, height: 0 })
  const hostScaleRef = useRef(hostScale)

  const reframe = useEffectEvent((factor: number) => {
    const element = ref.current
    if (!element || !ready) return
    const next = { width: element.clientWidth, height: element.clientHeight }
    const previous = sizeRef.current
    sizeRef.current = next
    const camera = read()
    if (!camera) return
    const view = reframeCamera(camera.offset, camera.scale, previous, next, factor)
    write(view.offset, view.scale, next)
  })

  useEffect(() => {
    const element = ref.current
    if (!element || !ready || typeof ResizeObserver === "undefined") return
    sizeRef.current = { width: element.clientWidth, height: element.clientHeight }
    const observer = new ResizeObserver(() => {
      const { width, height } = sizeRef.current
      if (element.clientWidth !== width || element.clientHeight !== height) reframe(1)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref, ready])

  // Before the `ResizeObserver` sees the frame the host resized with its zoom, else the resize applies twice
  useLayoutEffect(() => {
    const factor = hostScale / hostScaleRef.current
    hostScaleRef.current = hostScale
    if (factor !== 1) reframe(factor)
  }, [hostScale])
}
