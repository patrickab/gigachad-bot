// Live references of a chat: attach any app or disk file by its path, and write an edited text back to its source.
import type { Attachment } from "@/lib/domain/types"
import { attachRootFile, loadFileViewerText, writeArchitectureSource, writeDocument, writeRootFile } from "."
import { announceFileChange } from "../state/fileEvents"
import { architectureResource } from "../state/resources"
import { fileViewerRawUrl } from "../urls"
import { baseName, extOf, kindOf } from "@/lib/paths"
import { architectureSlug, architectureSource, isArchitecturePath } from "@/lib/domain/architecturePaths"

function documentMime(path: string): string {
  const kind = kindOf(path)
  if (kind === "image") return `image/${extOf(path)}`
  if (kind === "pdf") return "application/pdf"
  return kind === "markdown" ? "text/markdown" : "text/plain"
}

/**
 * Attach any document as a live reference, which is read again on every send. `path` is an absolute path or a stored document's key.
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
 * - Answers the text the source holds afterwards
 * - `base` is the text `content` was made from: changes the source got since are merged in; rejects with ApiError 409, without
 *   writing, when they cannot be
 * - Throws for a source that is no text document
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
