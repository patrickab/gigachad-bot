// The camera as shown in this frame, outside React state: only the few parts that follow every frame subscribe to it.
import { useSyncExternalStore } from "react"
import type { Point } from "@/lib/domain/edgeRouting"

interface CameraFrame { offset: Point; scale: number; isMoving: boolean }

export interface LiveCamera {
  get: () => CameraFrame
  set: (frame: CameraFrame) => void
  subscribe: (listener: () => void) => () => void
}

export function createLiveCamera(initial: CameraFrame): LiveCamera {
  let current = initial
  const listeners = new Set<() => void>()
  return {
    get: () => current,
    set: (frame) => {
      current = frame
      listeners.forEach((listener) => listener())
    },
    subscribe: (listener) => {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
  }
}

/** What `select` picks from the live camera; renders again only when that changes. */
export function useLiveCamera<T>(camera: LiveCamera, select: (frame: CameraFrame) => T): T {
  const snapshot = () => select(camera.get())
  return useSyncExternalStore(camera.subscribe, snapshot, snapshot)
}
