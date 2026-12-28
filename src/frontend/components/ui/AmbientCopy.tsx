// The app's animated background, shown again inside a floating window.
"use client"

import { useEffect, useRef, useSyncExternalStore } from "react"
import { getAmbientCanvas, subscribeAmbientCanvas } from "@/lib/ambientCanvas"

const NO_CANVAS = () => null

/**
 * The part of the app's background that lies behind a window at `left` and `top`, as that window's own background.
 * Shows nothing while there is no background or the browser cannot copy it.
 */
export function AmbientCopy({ left, top }: { left: number; top: number }) {
  const source = useSyncExternalStore(subscribeAmbientCanvas, getAmbientCanvas, NO_CANVAS)
  const video = useRef<HTMLVideoElement>(null)
  useEffect(() => {
    const element = video.current
    if (!element || !source || typeof source.captureStream !== "function") return
    // A video of the canvas needs no second graphics context
    const stream = source.captureStream()
    element.srcObject = stream
    void element.play().catch(() => {})
    return () => {
      element.srcObject = null
      stream.getTracks().forEach((track) => track.stop())
    }
  }, [source])
  return <video ref={video} aria-hidden muted playsInline className="pointer-events-none absolute max-w-none object-fill"
    style={{ left: -left, top: -top, width: window.innerWidth, height: window.innerHeight }} />
}
