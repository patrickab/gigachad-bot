// Pan and zoom arithmetic of an unbounded canvas.
import type { Point } from "./edgeRouting"

export interface ViewportSize {
  width: number
  height: number
}

export interface InfiniteViewportCamera {
  scale: number
  centerX: number
  centerY: number
}

export type ZoomAnchor = "cursor" | "viewport-center"

/** Screen offset of the world origin for a camera centered on `centerX/centerY`. */
export function cameraToOffset(camera: InfiniteViewportCamera, viewport: ViewportSize): Point {
  return {
    x: viewport.width / 2 - camera.centerX * camera.scale,
    y: viewport.height / 2 - camera.centerY * camera.scale,
  }
}

export function offsetToCamera(offset: Point, scale: number, viewport: ViewportSize): InfiniteViewportCamera {
  return {
    scale,
    centerX: (viewport.width / 2 - offset.x) / scale,
    centerY: (viewport.height / 2 - offset.y) / scale,
  }
}

export function screenToWorld(point: Point, camera: InfiniteViewportCamera, viewport: ViewportSize): Point {
  const offset = cameraToOffset(camera, viewport)
  return {
    x: (point.x - offset.x) / camera.scale,
    y: (point.y - offset.y) / camera.scale,
  }
}

/** Scale the camera by `factor`. A "cursor" anchor keeps the world point under `cursor` fixed on screen. */
export function zoomCamera(
  camera: InfiniteViewportCamera,
  factor: number,
  viewport: ViewportSize,
  anchor: ZoomAnchor,
  cursor?: Point,
): InfiniteViewportCamera {
  const scale = camera.scale * factor
  if (anchor === "viewport-center" || !cursor) return { ...camera, scale }

  const world = screenToWorld(cursor, camera, viewport)
  return {
    scale,
    centerX: world.x - (cursor.x - viewport.width / 2) / scale,
    centerY: world.y - (cursor.y - viewport.height / 2) / scale,
  }
}

/** Shows world point `p` at screen point `p * scale + (x, y)`. */
export interface OffsetCamera { x: number; y: number; scale: number }

/** Zooms to `scale`, bringing the world point shown at `from` to `to`. */
export function zoomOffsetCamera(camera: OffsetCamera, scale: number, from: Point, to: Point = from): OffsetCamera {
  const ratio = scale / camera.scale
  return { x: to.x - (from.x - camera.x) * ratio, y: to.y - (from.y - camera.y) * ratio, scale }
}

/** Carries a view across a frame resize and a host zoom `factor`, keeping the world point at the frame's center centered. */
export function reframeCamera(offset: Point, scale: number, previous: ViewportSize, next: ViewportSize, factor = 1): { offset: Point, scale: number } {
  const camera = offsetToCamera(offset, scale, previous)
  const scaled = { ...camera, scale: camera.scale * factor }
  return { offset: cameraToOffset(scaled, next), scale: scaled.scale }
}
