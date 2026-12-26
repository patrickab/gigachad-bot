// What the message box and message views do with an attachment: re-reading a live reference from its source and saving edits.
// - A reference (`vaultPath`) follows its source; an upload keeps its own text
import type { Attachment } from "@/lib/domain/types"
import { fileViewerRawUrl, ApiError, writeReference } from "@/lib/client"

export function isImageAttachment(a: Attachment): boolean {
  return a.mime.startsWith("image/")
}

/** Re-read a document reference by its path (`attachReference` in the API module). */
export type AttachReference = (path: string) => Promise<Attachment>

/** Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried next time). */
export type ReferenceReads = Map<string, Attachment | "missing" | null>

/** Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text. */
export function liveReferencePaths(attachments: Attachment[]): string[] {
  return attachments.flatMap((a) => a.vaultPath && a.active && !a.missing ? [a.vaultPath] : [])
}

/** Read each distinct path in `paths` once. */
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads> {
  const unique = [...new Set(paths)]
  const results = await Promise.all(unique.map((path) => attachReference(path).catch((error) =>
    error instanceof ApiError && error.status === 404 ? "missing" as const : null)))
  return new Map(unique.map((path, i) => [path, results[i]]))
}

/**
 * `attachment` updated from the read of its source, itself when it was not read or the read failed.
 *
 * - Follows a moved file: the fresh `vaultPath` and `url` replace the old ones
 * - A missing source keeps the last known content and is marked `missing`. A PDF then shows its PDF-library copy
 * - A PDF whose extraction is still running keeps its previous extraction
 * - `extractionFailed` is the read's: an extraction can fail after the attach, or succeed on a later try
 */
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment {
  const read = attachment.vaultPath ? reads.get(attachment.vaultPath) : null
  if (read == null) return attachment
  if (read === "missing") {
    const url = attachment.mime === "application/pdf" ? fileViewerRawUrl(`PDFs/${attachment.name}`) : attachment.url
    return { ...attachment, url, missing: true }
  }
  return { ...attachment, content: read.content, parsedMd: read.parsedMd ?? attachment.parsedMd, vaultPath: read.vaultPath, url: read.url, extractionFailed: read.extractionFailed, extractionAdvice: read.extractionAdvice, missing: undefined }
}

/** The text of `attachment` that an edit changes: `parsedMd` wins over `content`. */
export function attachmentText(attachment: Attachment): string | undefined {
  return attachment.parsedMd ?? attachment.content
}

async function saveToSource(attachment: Attachment, path: string, text: string, base: string | undefined): Promise<string> {
  try {
    return await writeReference(path, text, base)
  } catch (error) {
    if (!(error instanceof ApiError && error.status === 409)) throw error
    // The route's own message may offer saving again, which here would be refused again
    throw new ApiError(`${attachment.name} changed meanwhile and cannot be merged, so your edit was not saved. Open it again to edit its current text.`, 409)
  }
}

/**
 * `attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was stored.
 *
 * - `base` is the text the edit was made from, given by an editor whose text can be older than the attachment's
 * - A missing reference is a read-only snapshot: saving it would recreate the deleted file
 */
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment> {
  if (attachment.missing) throw new Error(`${attachment.name} no longer exists`)
  const stored = attachment.vaultPath ? await saveToSource(attachment, attachment.vaultPath, text, base) : text
  return attachment.parsedMd != null ? { ...attachment, parsedMd: stored } : { ...attachment, content: stored }
}
