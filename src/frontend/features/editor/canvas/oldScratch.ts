// Moves the one unsaved canvas older builds kept in `localStorage` into a stored canvas.
import { createDocument } from "@/lib/client"
import { CANVAS_COLLECTIONS, parseCanvasDoc } from "@/lib/domain/canvasDocument"
import { readStorage, removeStorage } from "@/lib/storage"

const SCRATCH_STORAGE_KEY = "scratch-canvas-doc"

function hasContent(text: string): boolean {
  const doc = parseCanvasDoc(text)
  return CANVAS_COLLECTIONS.some((collection) => doc[collection].length > 0)
}

/**
 * Store the old scratch canvas as `Scratch <date>` under the general canvases.
 *
 * - It leaves `localStorage` only once the server stored it: a failure, or another tab storing it at the same moment
 *   under the same name, keeps it for the next start
 * - A text that is no canvas stays untouched
 */
export async function storeOldScratch(): Promise<void> {
  const text = readStorage(SCRATCH_STORAGE_KEY)
  if (!text?.trim()) return
  try {
    if (hasContent(text)) await createDocument("", `Scratch ${new Date().toISOString().slice(0, 10)}.canvas`, text)
    if (readStorage(SCRATCH_STORAGE_KEY) === text) removeStorage(SCRATCH_STORAGE_KEY)
  } catch (error) {
    console.error(`The old scratch canvas could not be stored, it stays in localStorage under "${SCRATCH_STORAGE_KEY}"`, error)
  }
}
