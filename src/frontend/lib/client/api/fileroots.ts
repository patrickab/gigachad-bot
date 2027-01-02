// Calls to the file routes: mounted folders, their trees and search, and reading, writing and attaching their files.
import { fileViewerRawUrl } from "../urls"
import { apiClient, dataOf, sendUntyped } from "../http/request"
import type { components } from "../generated/openapi"
import type { DirectoryListing, RootFile } from "@/lib/domain/files"
import type { Attachment } from "@/lib/domain/types"

type RootTree = components["schemas"]["FileTreeResponse"]

export async function listRootFiles(): Promise<{ enabled: boolean; files: RootFile[] }> {
  return dataOf(apiClient.GET("/api/fileroots/files"))
}

/** The files that match `query` best, ranked on the host; only those in `folder` when given. A blank query prepares the next search. */
export async function searchRootFiles(query: string, folder: string | null, signal?: AbortSignal): Promise<RootFile[]> {
  const { files } = await dataOf(apiClient.GET("/api/fileroots/search", { params: { query: { query, ...(folder ? { folder } : {}) } }, signal }))
  return files
}

/** Whether any file root is mounted, without listing its files. */
export async function fileRootsEnabled(signal?: AbortSignal): Promise<{ enabled: boolean }> {
  return dataOf(apiClient.GET("/api/fileroots/enabled", { signal }))
}

/** The absolute paths of the mounts that exist, without listing their files. */
export async function fileRootPaths(): Promise<string[]> {
  const { roots } = await dataOf(apiClient.GET("/api/fileroots/roots"))
  return roots
}

/** What a read of the mount tree lists besides the mounts and their own entries. */
export interface ShownFolders {
  /** Worktrees shown instead of their clones. */
  worktrees?: string[]
  /** Folders whose entries are listed, with the folders leading to them. */
  expanded?: string[]
  /** Folders listed with everything below them. */
  whole?: string[]
}

/** Every mount's tree, a mount listed with one of its `worktrees` shows that worktree instead. */
export async function fileRootTree({ worktrees = [], expanded = [], whole = [] }: ShownFolders = {}, signal?: AbortSignal): Promise<RootTree> {
  return dataOf(apiClient.GET("/api/fileroots/tree", { params: { query: { worktree: worktrees, shallow: true, expanded, whole } }, signal }))
}

export async function addFileRoot(path: string): Promise<void> {
  await dataOf(apiClient.POST("/api/fileroots/roots", { body: { path } }))
}

/** Clone an https or ssh git link into `~/git/<repository>` on the backend host and mount it. */
export async function cloneFileRoot(url: string): Promise<void> {
  await dataOf(apiClient.POST("/api/fileroots/clone", { body: { url } }))
}

export async function removeFileRoot(path: string): Promise<void> {
  await dataOf(apiClient.DELETE("/api/fileroots/roots", { params: { query: { path } }, keepalive: true }))
}

/** List a backend directory for picking a workspace; `~` is the backend user's home. */
export async function browseDirectories(path: string): Promise<DirectoryListing> {
  return dataOf(apiClient.GET("/api/fileroots/browse", { params: { query: { path } } }))
}

export async function readFileRootRendered(path: string): Promise<string> {
  const { content } = await dataOf(apiClient.GET("/api/fileroots/rendered", { params: { query: { path } } }))
  return content
}

/**
 * Write a mounted file.
 * - With `base`, the text `content` was made from, changes the file got since are merged in and the stored text is answered;
 *   rejects with ApiError 409, without writing, when they touch the same lines or the file is a `.canvas` or `.ipynb`
 * - With a `base` that is not empty a file that is gone is not written anew: rejects with ApiError 409 and code `file_gone`
 * - Without `base` the file is overwritten whatever it holds
 */
export async function writeRootFile(path: string, content: string, base: string | undefined): Promise<string | undefined> {
  const written = await dataOf(apiClient.POST("/api/fileroots/file", { body: { path, content, base } }))
  return written.content ?? (base === undefined ? undefined : content)
}

export async function loadFileViewerText(path: string): Promise<string> {
  const { content } = await dataOf(apiClient.GET("/api/fileviewer/text", { params: { query: { path } } }))
  return content
}

/** The ETag of the file's raw bytes, asked for with only the first of them; null when the answer names none. */
export async function fileViewerRawETag(path: string): Promise<string | null> {
  const firstByte: RequestInit = { headers: { Range: "bytes=0-0" }, cache: "no-store" }
  const { response } = await sendUntyped(fileViewerRawUrl(path), firstByte, "blob")
  return response.headers.get("ETag")
}

/** Attach the file at `path` as a live reference, without a copy. */
export async function attachRootFile(path: string): Promise<Attachment> {
  const attached = await dataOf(apiClient.POST("/api/fileroots/attach", { params: { query: { path } } }))
  if (!attached.path) throw new Error(`The file-root attach of ${path} answered without a path`)
  return {
    ...attached,
    content: attached.content ?? undefined,
    parsedMd: attached.parsedMd ?? undefined,
    active: true,
    vaultPath: attached.path,
    url: fileViewerRawUrl(attached.path),
  }
}
