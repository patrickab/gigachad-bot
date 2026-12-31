// The space that canvas content takes, in canvas units.
import { A4_ASPECT, FALLBACK_ASPECT, type CanvasAttachment, type CanvasDocument, type CanvasFrame } from "@/lib/domain/canvasDocument"
import { attachmentTraits } from "@/lib/domain/canvasAttachments"
import { pointsBounds, type Bounds, type StrokeData } from "@/lib/drawing"

// Image frames store no height: their bounds assume the fallback aspect
export function frameHeight(frame: CanvasFrame): number {
  return frame.width * (frame.kind === "page" ? A4_ASPECT : FALLBACK_ASPECT)
}

export function attachmentHeight(attachment: CanvasAttachment): number {
  if (attachment.height !== undefined) return attachment.height
  const defaultSize = attachmentTraits[attachment.kind].defaultSize
  return "aspect" in defaultSize ? attachment.width * defaultSize.aspect : defaultSize.height
}

export function inkBounds(strokes: readonly StrokeData[]): Bounds | null {
  return pointsBounds(strokes.flatMap((stroke) => stroke.points))
}

/** Null for an empty canvas. `ink` takes bounds of its strokes that are already known. */
export function contentBounds(document: CanvasDocument, ink = inkBounds(document.strokes)): Bounds | null {
  const boxes = [
    ...document.frames.map((frame) => ({ x: frame.x, y: frame.y, width: frame.width, height: frameHeight(frame) })),
    ...document.attachments.map((attachment) => ({ x: attachment.x, y: attachment.y, width: attachment.width, height: attachmentHeight(attachment) })),
    ...document.texts,
    ...document.shapes,
  ]
  const corners = boxes.flatMap((box) => [[box.x, box.y], [box.x + box.width, box.y + box.height]])
  const inkCorners = ink ? [[ink.minX, ink.minY], [ink.maxX, ink.maxY]] : []
  return pointsBounds([...corners, ...inkCorners])
}
