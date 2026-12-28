// Puts images into LaTeX and Markdown files: a pasted screenshot, a saved plot or a diagram is stored in `imgs/` beside the document.
import { drawDiagramForPrint } from "@gigachad/chat-ui"
import { storeWorkbenchDiagram, storeWorkbenchImage, storeWorkbenchPlot, announceFileChange } from "@/lib/client"
import type { StoredImage } from "@/lib/domain/latex"
import { errorMessage } from "@/lib/utils"

function takesImages(path: string): boolean {
  return path.startsWith("/") && /\.(tex|md)$/i.test(path)
}

async function storeClipboardImage(path: string, image: Blob): Promise<StoredImage> {
  if (!takesImages(path)) throw new Error("Images paste only into LaTeX or Markdown files on disk")
  try {
    return announced(await storeWorkbenchImage(path, image))
  } catch (cause) {
    throw new Error(errorMessage(cause, "Could not store the image"))
  }
}

/** Store the saved plot *plot* as a still image next to the document at *path*. */
export async function storePlotImage(path: string, plot: string): Promise<StoredImage> {
  return announced(await storeWorkbenchPlot(path, plot))
}

/** Store the diagram *fence* as a PDF next to the LaTeX file at *path*, named after *name*. */
export async function storeDiagramImage(path: string, name: string, fence: string): Promise<StoredImage> {
  return announced(await storeWorkbenchDiagram(path, name, await drawDiagramForPrint(fence)))
}

function announced(stored: StoredImage): StoredImage {
  for (const changed of [stored.path, ...stored.changed]) announceFileChange(changed)
  return stored
}

/** The PNG a paste carries. None when it also carries plain text: copied spreadsheet cells come with a picture and paste as text. */
function pastedImage(clipboard: DataTransfer | null): Blob | null {
  if (!clipboard) return null
  const items = Array.from(clipboard.items)
  if (items.some((item) => item.kind === "string" && item.type === "text/plain")) return null
  return items.find((item) => item.kind === "file" && item.type === "image/png")?.getAsFile() ?? null
}

/** Take PNGs pasted inside `element` and store each next to the document `documentPath()` names. Other pastes stay with the element. */
export function storePastedImages(element: HTMLElement, documentPath: () => string, { onStored, onFailed }: { onStored: (image: StoredImage) => void; onFailed: (message: string) => void }) {
  // Capturing, so the paste stops before the handlers of what lies inside
  element.addEventListener("paste", (event) => {
    const image = pastedImage(event.clipboardData)
    if (!image) return
    event.preventDefault()
    event.stopPropagation()
    storeClipboardImage(documentPath(), image).then(onStored, (error) => onFailed(errorMessage(error, "Could not store the image")))
  }, true)
}

/** What the browser clipboard pastes into the document at *path*: its plain text, else a PNG, stored, as the reference to it. Rejects with a readable message. */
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
