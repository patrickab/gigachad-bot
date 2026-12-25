// Renders canvases to JPEG with their image frames, for screenshots, PDF export and attaching a canvas to a chat.
// A canvas's windows (its `attachments`) are not drawn into the picture of saved canvas text.
import { parseCanvasDoc, type CanvasFrame } from "@/lib/domain/canvasDocument"
import { renderCanvasToJpeg, type EmbedRect } from "@/lib/canvasExport"
import { fileViewerRawUrl } from "@/lib/client"

/** Embed rects of a canvas's image frames. */
export function imageFrameEmbeds(frames: readonly CanvasFrame[]): EmbedRect[] {
  return frames
    .filter((frame) => frame.kind === "image" && frame.path)
    .map((frame) => ({ url: fileViewerRawUrl(frame.path!), x: frame.x, y: frame.y, width: frame.width }))
}

export interface CanvasPicture {
  jpeg: Blob
  isMissingWindows: boolean
}

/** Rasterize saved canvas text into a JPEG without its windows, or null when it holds no ink, text or images. */
export async function renderCanvasTextToJpeg(text: string): Promise<CanvasPicture | null> {
  if (!text.trim()) return null
  const doc = parseCanvasDoc(text)
  const images = imageFrameEmbeds(doc.frames)
  if (!doc.strokes.length && !doc.texts.length && images.length === 0) return null
  const jpeg = await renderCanvasToJpeg(doc.strokes, 20, images, doc.texts)
  return jpeg && { jpeg, isMissingWindows: doc.attachments.length > 0 }
}
