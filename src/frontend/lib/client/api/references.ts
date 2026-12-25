// Live chat references: attach any app or disk file by path, re-read on every send, and write a text reference back to its source.
// - A write to a stored document is announced here: this device's own change events never reach its open editors
import type { Attachment } from "@/lib/domain/types"
import { attachRootFile, loadFileViewerText, writeArchitectureSource, writeDocument, writeRootFile } from "."
import { announceFileChange } from "../state/fileEvents"
import { architectureResource } from "../state/resources"
import { fileViewerRawUrl } from "../urls"
import { baseName, extOf, kindOf } from "@/lib/paths"
import { architectureSlug, architectureSource, isArchitecturePath } from "@/lib/domain/architecturePaths"

/** MIME by extension for app documents, matching the backend's guess for the kinds the chat tells apart. */
function documentMime(path: string): string {
  const kind = kindOf(path)
  if (kind === "image") return `image/${extOf(path)}`
  if (kind === "pdf") return "application/pdf"
  return kind === "markdown" ? "text/markdown" : "text/plain"
}

/**
 * Attach any document as a live reference, re-read on every send.
 *
 * - Mount files (absolute paths) go through the attach route, which follows moved files
 * - So do library PDFs (`PDFs/<name>`) and stored project PDFs, whose extracted text it answers
 * - Other app documents (logical keys) are read by key, text only
 */
export async function attachReference(path: string): Promise<Attachment> {
  const isProjectPdf = path.startsWith("project/") && kindOf(path) === "pdf"
  if (path.startsWith("/") || path.startsWith("PDFs/") || isProjectPdf) return attachRootFile(path)
  const mime = documentMime(path)
  const content = mime.startsWith("text/") ? await loadFileViewerText(path) : undefined
  return { name: baseName(path), mime, url: fileViewerRawUrl(path), active: true, vaultPath: path, content }
}

/**
 * Save `content` to the source of the text reference `path` (an `Attachment.vaultPath`) and tell every open view of it.
 *
 * - Mount files in place, project documents (`project/<slug>/document/<name>`) and loose notes (`note/<name>`) by name, architecture sources in their workspace, whose shared value is updated
 * - `base` is the text `content` was made from: changes the source got since are merged in, an `ApiError` of status 409 when
 *   they cannot be, nothing is written then
 * - Answers the text the source holds afterwards
 * - Stored documents are announced (`announceFileChange`), the file watch reports mount files
 * - Throws for sources that are not text documents (PDFs, images), so a text edit never overwrites them
 */
export async function writeReference(path: string, content: string, base: string | undefined): Promise<string> {
  if (!documentMime(path).startsWith("text/")) throw new Error(`Not a text document: ${path}`)
  if (path.startsWith("/")) return await writeRootFile(path, content, base) ?? content
  const stored = await writeStoredDocument(path, content, base)
  announceFileChange(path)
  return stored
}

async function writeStoredDocument(path: string, content: string, base: string | undefined): Promise<string> {
  if (isArchitecturePath(path)) {
    const slug = architectureSlug(path)
    architectureResource(slug).set(await writeArchitectureSource(slug, architectureSource(path), content, base))
    // The answer holds no source text, which may be merged and pruned
    return loadFileViewerText(path).catch(() => content)
  }
  const projectDocument = /^project\/([^/]+)\/document\/([^/]+)$/.exec(path)
  if (projectDocument) {
    return (await writeDocument(projectDocument[1], projectDocument[2], content, base)).content ?? content
  }
  const note = /^note\/([^/]+)$/.exec(path)
  if (note) {
    return (await writeDocument("", note[1], content, base)).content ?? content
  }
  throw new Error(`Not a text document: ${path}`)
}
