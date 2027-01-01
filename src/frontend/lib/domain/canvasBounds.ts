// The space that canvas content takes, in canvas units.
import { A4_ASPECT, FALLBACK_ASPECT, type CanvasAttachment, type CanvasDocument, type CanvasFrame } from "@/lib/domain/canvasDocument"
import { attachmentTraits } from "@/lib/domain/canvasAttachments"
import { boundsOverlap, pointsBounds, strokeBounds, type Bounds, type StrokeData } from "@/lib/drawing"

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
  const corners = strokes.flatMap((stroke) => {
    const bounds = strokeBounds(stroke)
    return bounds ? [[bounds.minX, bounds.minY], [bounds.maxX, bounds.maxY]] : []
  })
  return pointsBounds(corners)
}

/** The strokes and text notes of `document` that `view` shows any part of. */
export function inkAndNotesInView({ strokes, texts }: CanvasDocument, view: Bounds): Pick<CanvasDocument, "strokes" | "texts"> {
  const isStrokeInView = (stroke: StrokeData) => {
    const bounds = strokeBounds(stroke)
    if (!bounds) return false
    const { width } = stroke
    return boundsOverlap({ minX: bounds.minX - width, minY: bounds.minY - width, maxX: bounds.maxX + width, maxY: bounds.maxY + width }, view)
  }
  return {
    strokes: strokes.filter(isStrokeInView),
    texts: texts.filter(({ x, y, width, height }) => boundsOverlap({ minX: x, minY: y, maxX: x + width, maxY: y + height }, view)),
  }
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
