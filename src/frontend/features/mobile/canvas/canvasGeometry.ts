// Geometry of the phone's canvas viewer: window sizes, the content's bounds and the camera that maps canvas to screen.
import { A4_ASPECT, FALLBACK_ASPECT, type CanvasAttachment, type CanvasDocument, type CanvasFrame } from "@/lib/domain/canvasDocument"
import { attachmentTraits } from "@/lib/domain/canvasAttachments"
import { pointsBounds, type Bounds } from "@/lib/drawing"

/** Screen position of canvas point (px, py): (px * scale + x, py * scale + y). */
export interface Camera { scale: number; x: number; y: number }

export const MIN_SCALE = 0.05
export const MAX_SCALE = 8
const FILLED_SCREEN_SHARE = 0.92
const MAX_FIT_SCALE = 1.5

export function clampScale(scale: number): number {
  return Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale))
}

// Image frames store no height: their bounds assume the fallback aspect
export function frameHeight(frame: CanvasFrame): number {
  return frame.width * (frame.kind === "page" ? A4_ASPECT : FALLBACK_ASPECT)
}

export function attachmentHeight(attachment: CanvasAttachment): number {
  if (attachment.height !== undefined) return attachment.height
  const defaultSize = attachmentTraits[attachment.kind].defaultSize
  return "aspect" in defaultSize ? attachment.width * defaultSize.aspect : defaultSize.height
}

/** Null for an empty canvas. */
export function contentBounds(document: CanvasDocument): Bounds | null {
  const boxes = [
    ...document.frames.map((frame) => ({ x: frame.x, y: frame.y, width: frame.width, height: frameHeight(frame) })),
    ...document.attachments.map((attachment) => ({ x: attachment.x, y: attachment.y, width: attachment.width, height: attachmentHeight(attachment) })),
    ...document.texts,
  ]
  const corners = boxes.flatMap((box) => [[box.x, box.y], [box.x + box.width, box.y + box.height]])
  const strokePoints = document.strokes.flatMap((stroke) => stroke.points)
  return pointsBounds([...corners, ...strokePoints])
}

export function fitCamera(bounds: Bounds | null, width: number, height: number): Camera {
  if (!bounds) return { scale: 1, x: width / 2, y: height / 2 }
  const contentWidth = Math.max(bounds.maxX - bounds.minX, 1)
  const contentHeight = Math.max(bounds.maxY - bounds.minY, 1)
  const scale = clampScale(Math.min(MAX_FIT_SCALE, FILLED_SCREEN_SHARE * Math.min(width / contentWidth, height / contentHeight)))
  const centerX = (bounds.minX + bounds.maxX) / 2
  const centerY = (bounds.minY + bounds.maxY) / 2
  return { scale, x: width / 2 - centerX * scale, y: height / 2 - centerY * scale }
}

/** Zooms about the gesture's start centre (cx, cy), following the fingers' current centre (mx, my). */
export function pinchCamera(start: Camera, frame: { ratio: number; cx: number; cy: number; mx: number; my: number }): Camera {
  const scale = clampScale(start.scale * frame.ratio)
  const anchorX = (frame.cx - start.x) / start.scale
  const anchorY = (frame.cy - start.y) / start.scale
  return { scale, x: frame.mx - anchorX * scale, y: frame.my - anchorY * scale }
}
