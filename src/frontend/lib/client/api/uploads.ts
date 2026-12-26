// Chat upload routes under /files.
// - Typed by the backend's schema through `apiClient`; uploads send a FormData body, which openapi-fetch passes as is
// - Keeps the last uploaded images, videos and PDFs, so this page shows and sends them without downloading them again
import type { components } from "../generated/openapi"
import { chatFileUrl } from "../urls"
import { apiClient, dataOf, fileForm } from "../http/request"
import type { Attachment } from "@/lib/domain/types"

type Schemas = components["schemas"]
type AttachResult = Schemas["AttachResult"]
/** The schema types a multipart file part as a string. */
type UploadForm = Schemas["Body_upload_file_api_files_upload_post"]

const UPLOAD_BASE_TIMEOUT_MS = 30_000
const UPLOAD_TIMEOUT_MS_PER_MEGABYTE = 200
const BYTES_PER_MEGABYTE = 1e6

/** How many uploaded files stay in memory, the oldest is dropped first and then loads from the backend. */
const MAX_LOCAL_FILES = 20

/** The media files behind this page's uploads, by attachment URL, oldest first. */
const localFiles = new Map<string, File>()
const objectUrls = new WeakMap<File, string>()

/** The `blob:` URL of `file`, the same one on every call until `releaseObjectUrl`. */
export function objectUrlOf(file: File): string {
  const existing = objectUrls.get(file)
  if (existing) return existing
  const url = URL.createObjectURL(file)
  objectUrls.set(file, url)
  return url
}

/** Drop the `blob:` URL of `file`, unless the file is kept for its attachment (`keepLocalFile`). */
export function releaseObjectUrl(file: File): void {
  const url = objectUrls.get(file)
  if (!url || [...localFiles.values()].includes(file)) return
  URL.revokeObjectURL(url)
  objectUrls.delete(file)
}

/** Show and read the attachment at `url` from `file` from now on. */
export function keepLocalFile(url: string, file: File): void {
  const replaced = localFiles.get(url)
  localFiles.delete(url)
  localFiles.set(url, file)
  if (replaced) releaseObjectUrl(replaced)
  if (localFiles.size <= MAX_LOCAL_FILES) return
  const [oldestUrl, oldestFile] = localFiles.entries().next().value!
  localFiles.delete(oldestUrl)
  releaseObjectUrl(oldestFile)
}

/** The file this page uploaded as the attachment at `url`, none when it is not kept. */
export function localFile(url: string): File | undefined {
  return localFiles.get(url)
}

/** The source to show an attachment from: the uploaded file while this page has it, else `url`. */
export function mediaSource(url: string): string {
  const file = localFiles.get(url)
  return file ? objectUrlOf(file) : url
}

function toChatAttachment(result: AttachResult, chatId: string, slug: string | null): Attachment {
  const { content, parsedMd, ...file } = result
  return { ...file, content: content ?? undefined, parsedMd: parsedMd ?? undefined, active: true, url: chatFileUrl(chatId, file.name, slug) }
}

/**
 * A deadline that grows with the file's size.
 *
 * The dev backend's reloader keeps its listening socket while it restarts: an upload in that gap is accepted and never
 * answered. The deadline turns the hang into a failed upload.
 */
function uploadDeadline(file: File): AbortSignal {
  const transferMs = (file.size / BYTES_PER_MEGABYTE) * UPLOAD_TIMEOUT_MS_PER_MEGABYTE
  return AbortSignal.timeout(Math.round(UPLOAD_BASE_TIMEOUT_MS + transferMs))
}

export async function uploadFile(chatId: string, file: File, slug: string | null = null, overwrite = false): Promise<Attachment> {
  const query = { chat_id: chatId, slug, overwrite }
  const form = fileForm(file) as unknown as UploadForm
  const signal = uploadDeadline(file)
  const attachment = toChatAttachment(await dataOf(apiClient.POST("/api/files/upload", { params: { query }, body: form, signal })), chatId, slug)
  if (/^(image|video)\/|^application\/pdf$/.test(file.type)) keepLocalFile(attachment.url, file)
  return attachment
}

interface ParsedAttachment {
  name: string
  parsedMd: string | null
  extractionFailed: boolean
  extractionAdvice?: string | null
}

export async function parseFiles(chatId: string, filenames: string[], slug: string | null = null): Promise<ParsedAttachment[]> {
  const query = { chat_id: chatId, filenames, slug }
  const results = await dataOf(apiClient.POST("/api/files/parse", { params: { query } }))
  return results.map((result) => ({ ...result, parsedMd: result.parsedMd ?? null }))
}

export async function deleteAttachment(chatId: string, filename: string, slug: string | null = null): Promise<void> {
  // keepalive: a deletion committed while the page unloads still reaches the backend
  const params = { path: { chat_id: chatId, filename }, query: { slug } }
  await dataOf(apiClient.DELETE("/api/files/chat/{chat_id}/att/{filename}", { params, keepalive: true }))
}
