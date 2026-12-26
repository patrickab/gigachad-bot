// Images for LaTeX and Markdown files, stored in `imgs/` beside the document: a pasted screenshot, a saved plot or diagram. Pastes clipboard text too.
import { drawDiagramForPrint } from "@gigachad/chat-ui"
import { storeWorkbenchDiagram, storeWorkbenchImage, storeWorkbenchPlot, announceFileChange } from "@/lib/client"
import type { StoredImage } from "@/lib/domain/latex"
import { errorMessage } from "@/lib/utils"

/** Whether a screenshot can be pasted into the file at *path*: an absolute LaTeX or Markdown file. */
function takesImages(path: string): boolean {
  return path.startsWith("/") && /\.(tex|md)$/i.test(path)
}

/** Store the PNG in `imgs/` next to the document at *path*, announce what changed, resolve to the stored image. Rejects with a readable message. */
export async function storeClipboardImage(path: string, image: Blob): Promise<StoredImage> {
  if (!takesImages(path)) throw new Error("Images paste only into LaTeX or Markdown files on disk")
  try {
    return announced(await storeWorkbenchImage(path, image))
  } catch (cause) {
    throw new Error(errorMessage(cause, "Could not store the image"))
  }
}

/** Store the saved plot *plot* as a still image next to the document at *path*, like `storeClipboardImage`. */
export async function storePlotImage(path: string, plot: string): Promise<StoredImage> {
  return announced(await storeWorkbenchPlot(path, plot))
}

/** Store the diagram *fence* as a PDF next to the LaTeX file at *path*, like `storePlotImage`, named after *name*. */
export async function storeDiagramImage(path: string, name: string, fence: string): Promise<StoredImage> {
  return announced(await storeWorkbenchDiagram(path, name, await drawDiagramForPrint(fence)))
}

function announced(stored: StoredImage): StoredImage {
  for (const changed of [stored.path, ...stored.changed]) announceFileChange(changed)
  return stored
}

/** What the browser clipboard pastes into the document at *path*: the plain text, else a PNG as its stored reference and a newline. Rejects with a readable message. */
export async function readClipboardForPaste(path: string): Promise<string> {
  let items: ClipboardItems
  try {
    items = await navigator.clipboard.read()
  } catch {
    throw new Error("Clipboard access denied")
  }
  const text = items.find((item) => item.types.includes("text/plain"))
  if (text) return await (await text.getType("text/plain")).text()
  const image = items.find((item) => item.types.includes("image/png"))
  return image ? `${(await storeClipboardImage(path, await image.getType("image/png"))).reference}\n` : ""
}
