// The camera of the phone's canvas viewer: its zoom limits and the fit that shows all content.
import type { OffsetCamera } from "@/lib/domain/viewport"
import type { Bounds } from "@/lib/drawing"

export const MIN_SCALE = 0.05
export const MAX_SCALE = 8
const FILLED_SCREEN_SHARE = 0.92
const MAX_FIT_SCALE = 1.5

export function clampScale(scale: number): number {
  return Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale))
}

export function fitCamera(bounds: Bounds | null, width: number, height: number): OffsetCamera {
  if (!bounds) return { scale: 1, x: width / 2, y: height / 2 }
  const contentWidth = Math.max(bounds.maxX - bounds.minX, 1)
  const contentHeight = Math.max(bounds.maxY - bounds.minY, 1)
  const scale = clampScale(Math.min(MAX_FIT_SCALE, FILLED_SCREEN_SHARE * Math.min(width / contentWidth, height / contentHeight)))
  const centerX = (bounds.minX + bounds.maxX) / 2
  const centerY = (bounds.minY + bounds.maxY) / 2
  return { scale, x: width / 2 - centerX * scale, y: height / 2 - centerY * scale }
}
