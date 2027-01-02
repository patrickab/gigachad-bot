// Re-reads an attachment that references a source (`vaultPath`), saves edits of an attachment's text, and finds and deletes the
// stored upload behind an attachment.
import { isRefusedOverStored } from "@/hooks/useRootFileDocument"
import type { Attachment } from "@/lib/domain/types"
import { deleteAttachment, fileViewerRawUrl, ApiError, writeReference } from "@/lib/client"

export function isImageAttachment(a: Attachment): boolean {
  return a.mime.startsWith("image/")
}

const UPLOAD_KEY_IN_URL = /\/api\/assets\/(attachment\/[^?#]+)/
const CHAT_UPLOAD_KEY = /^attachment\/(?:project\/([^/]+)\/)?chat\/([^/]+)\/(.+)$/

/** The storage key in the attachment's URL, null when it is no upload's. */
export function uploadKey(attachment: Attachment): string | null {
  const encodedKey = UPLOAD_KEY_IN_URL.exec(attachment.url)?.[1]
  return encodedKey ? decodeURIComponent(encodedKey) : null
}

/** Where the upload behind `attachment` is stored, null when its URL names none. */
export function storedUpload(attachment: Attachment): { chatId: string; name: string; slug: string | null } | null {
  const upload = CHAT_UPLOAD_KEY.exec(uploadKey(attachment) ?? "")
  if (!upload) return null
  const [, slug = null, chatId, name] = upload
  return { chatId, name, slug }
}

/**
 * Delete the upload behind an attachment of an agent thread's draft, in the background.
 * It may lie under another conversation than the thread's: a launcher's, or the empty chat the draft began in.
 */
export function deleteThreadUpload(attachment: Attachment): void {
  const upload = storedUpload(attachment)
  // A failed delete goes unshown: the leftover upload only takes storage
  if (upload) deleteAttachment(upload.chatId, upload.name, upload.slug).catch(() => {})
}

export type AttachReference = (path: string) => Promise<Attachment>

/** Per path the fresh attachment, `"missing"` for a 404, null for any other failure. */
export type ReferenceReads = Map<string, Attachment | "missing" | null>

/** Paths a send re-reads: active references that were not missing last time. */
export function liveReferencePaths(attachments: Attachment[]): string[] {
  return attachments.flatMap((a) => a.vaultPath && a.active && !a.missing ? [a.vaultPath] : [])
}

export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads> {
  const unique = [...new Set(paths)]
  const results = await Promise.all(unique.map((path) => attachReference(path).catch((error) =>
    error instanceof ApiError && error.status === 404 ? "missing" as const : null)))
  return new Map(unique.map((path, i) => [path, results[i]]))
}

/** `attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`. */
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment {
  const read = attachment.vaultPath ? reads.get(attachment.vaultPath) : null
  if (read == null) return attachment
  if (read === "missing") {
    const url = attachment.mime === "application/pdf" ? fileViewerRawUrl(`PDFs/${attachment.name}`) : attachment.url
    return { ...attachment, url, missing: true }
  }
  return { ...attachment, content: read.content, parsedMd: read.parsedMd ?? attachment.parsedMd, vaultPath: read.vaultPath, url: read.url, extractionFailed: read.extractionFailed, extractionAdvice: read.extractionAdvice, missing: undefined }
}

/** The text an edit changes. */
export function attachmentText(attachment: Attachment): string | undefined {
  return attachment.parsedMd ?? attachment.content
}

async function saveToSource(attachment: Attachment, path: string, text: string, base: string | undefined): Promise<string> {
  try {
    return await writeReference(path, text, base)
  } catch (error) {
    if (!isRefusedOverStored(error)) throw error
    // The route's message may offer saving again, which here would be refused again
    throw new ApiError(`${attachment.name} changed meanwhile and cannot be merged, so your edit was not saved. Open it again to edit its current text.`, 409)
  }
}

/**
 * `attachment` holding `text`, or what its source stored for it when it is a reference.
 * `base` is the text the edit was made from, which can be older than the attachment's.
 */
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment> {
  // Saving a missing reference would recreate the deleted file
  if (attachment.missing) throw new Error(`${attachment.name} no longer exists`)
  const stored = attachment.vaultPath ? await saveToSource(attachment, attachment.vaultPath, text, base) : text
  return attachment.parsedMd != null ? { ...attachment, parsedMd: stored } : { ...attachment, content: stored }
}
