// Project document routes under /api/documents, typed by the backend's schema through `apiClient`.
// - A document's `children` arrive untyped on the wire: `asDocument` narrows them to the file tree they hold
import { apiClient, dataOf, fileForm } from "../http/request"
import type { components } from "../generated/openapi"
import type { ProjectDocument } from "@/lib/domain/projects"

type Schemas = components["schemas"]
type DocumentList = Schemas["FileListResponse"]

/** The schema's multipart body: it types the file part as a string, the form carries the bytes; openapi-fetch sends FormData as is. */
type FileUpload = { file: string }

const asDocument = (document: Schemas["FileMeta"]) => document as ProjectDocument
const documentsOf = (data: DocumentList) => data.documents.map(asDocument)

/** Add file-root files to a project's documents: a folder holding a root `.tex` stays one folder entry, other folders expand to their valid files. */
export async function addRootFilesToProject(slug: string, paths: string[]): Promise<ProjectDocument[]> {
  return documentsOf(await dataOf(apiClient.POST("/api/fileroots/add-to-project", { body: { slug, paths } })))
}

export async function listProjectDocuments(slug: string, signal?: AbortSignal): Promise<ProjectDocument[]> {
  return documentsOf(await dataOf(apiClient.GET("/api/documents", { params: { query: { slug } }, signal })))
}

export async function listAllDocuments(): Promise<ProjectDocument[]> {
  return documentsOf(await dataOf(apiClient.GET("/api/documents/all")))
}

export async function listNotes(signal?: AbortSignal): Promise<ProjectDocument[]> {
  return documentsOf(await dataOf(apiClient.GET("/api/documents/notes", { signal })))
}

export async function addDocument(slug: string, path: string): Promise<ProjectDocument> {
  return asDocument(await dataOf(apiClient.POST("/api/documents/add", { params: { query: { slug } }, body: { path } })))
}

/** Delete `path` from project `slug`; resolves with the keys and absolute paths that are gone (a mounted file only unlinked stays out). */
export async function removeDocument(slug: string, path: string): Promise<string[]> {
  // keepalive: a deletion committed while the page unloads still reaches the backend
  const query = { slug, path }
  return (await dataOf(apiClient.DELETE("/api/documents", { params: { query }, keepalive: true }))).removed
}

export async function moveDocument(path: string, fromSlug: string, toSlug: string): Promise<ProjectDocument> {
  const body = { path, from_slug: fromSlug, to_slug: toSlug }
  return asDocument(await dataOf(apiClient.POST("/api/documents/move", { body })))
}

/** Move the stored project file `path` into the file-root `folder`, every project then references the file on disk. */
export async function moveDocumentToFolder(path: string, folder: string): Promise<ProjectDocument> {
  return asDocument(await dataOf(apiClient.POST("/api/documents/move-to-folder", { body: { path, folder } })))
}

/** The renamed document, and the absolute paths of other files the rename rewrote to follow it (references to it). */
export type RenamedDocument = ProjectDocument & { changed: string[] }

export async function renameDocument(slug: string, path: string, name: string): Promise<RenamedDocument> {
  // `changed` has a default on the backend, so every answer carries it
  return dataOf(apiClient.POST("/api/documents/rename", { body: { slug, path, name } })) as Promise<RenamedDocument>
}

/** Store the new document `name`, rejected with 409 when the name is taken. */
export async function createDocument(slug: string, name: string, content: string = ""): Promise<ProjectDocument> {
  return asDocument(await dataOf(apiClient.POST("/api/documents/write", { body: { slug, name, content, create: true } })))
}

/**
 * Save the document `name`, over the stored one when it exists.
 * - With `base`, the text `content` was made from, changes the document got since are merged in and the stored text is
 *   answered; an `ApiError` of status 409 when they cannot be, nothing is written then
 */
export async function writeDocument(slug: string, name: string, content: string, base: string | undefined): Promise<ProjectDocument & { content?: string }> {
  const body = { slug, name, content, base, create: false }
  const { content: stored, ...document } = await dataOf(apiClient.POST("/api/documents/write", { body }))
  return { ...asDocument(document), content: stored ?? (base === undefined ? undefined : content) }
}

export async function writeBinaryDocument(slug: string, filename: string, blob: Blob): Promise<ProjectDocument> {
  const body = fileForm(blob, filename) as unknown as FileUpload
  return asDocument(await dataOf(apiClient.POST("/api/documents/write-binary", { params: { query: { slug } }, body })))
}
