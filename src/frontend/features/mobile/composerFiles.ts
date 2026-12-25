// Files the phone composer holds, and their way to an agent thread and back.
// - A photo larger than `MAX_EDGE_PX` is scaled down first: a phone camera's original is many megabytes, which a
//   mobile connection sends slowly and the model scales down anyway
import type { OutgoingImage, TakenBackMessage } from "@/lib/client"

const MAX_EDGE_PX = 2000
const QUALITY = 0.85
/** Formats with transparency, which JPEG would turn black. */
const KEPT_TYPES = ["image/png", "image/webp"]

export const isImageFile = (file: File): boolean => file.type.startsWith("image/")

/** `file` at most `MAX_EDGE_PX` on its long edge; itself when it is small enough or the browser cannot decode it. */
export async function scaledPhoto(file: File): Promise<File> {
  if (!isImageFile(file) || file.type === "image/gif" || file.type === "image/svg+xml") return file
  const bitmap = await createImageBitmap(file).catch(() => null)
  if (!bitmap) return file
  const scale = MAX_EDGE_PX / Math.max(bitmap.width, bitmap.height)
  if (scale >= 1) {
    bitmap.close()
    return file
  }
  const canvas = document.createElement("canvas")
  canvas.width = Math.round(bitmap.width * scale)
  canvas.height = Math.round(bitmap.height * scale)
  canvas.getContext("2d")?.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
  bitmap.close()
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, KEPT_TYPES.includes(file.type) ? file.type : "image/jpeg", QUALITY))
  if (!blob) return file
  // A browser that cannot write WebP answers a PNG
  return new File([blob], `${file.name.replace(/\.[^.]+$/, "")}.${blob.type.replace("image/", "").replace("jpeg", "jpg")}`, { type: blob.type })
}

/** `work` for one file after another: camera photos decoded all at once can exceed a phone's memory. */
export async function oneByOne<T>(files: readonly File[], work: (file: File) => Promise<T>): Promise<T[]> {
  const results: T[] = []
  for (const file of files) results.push(await work(file))
  return results
}

function dataUrlOf(file: File): Promise<string> {
  const { promise, resolve, reject } = Promise.withResolvers<string>()
  const reader = new FileReader()
  reader.onload = () => resolve(String(reader.result))
  reader.onerror = () => reject(reader.error)
  reader.readAsDataURL(file)
  return promise
}

/** The composer's images as an agent thread takes them. */
export function outgoingImages(files: readonly File[]): Promise<OutgoingImage[]> {
  return oneByOne(files, async (file) => {
    const dataUrl = await dataUrlOf(await scaledPhoto(file))
    const [head, data] = dataUrl.split(",", 2)
    return { type: "image" as const, data, mimeType: head.slice("data:".length).split(";")[0] }
  })
}

/** The images of a message taken off the queue, for the composer. */
export function filesOfMessage(message: TakenBackMessage): File[] {
  return message.images.map(({ data, mimeType }, index) => {
    const bytes = Uint8Array.from(atob(data), (character) => character.charCodeAt(0))
    return new File([bytes], `image-${index + 1}.${mimeType.split("/")[1] ?? "png"}`, { type: mimeType })
  })
}
