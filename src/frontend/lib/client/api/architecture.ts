// Architecture model routes under /api/architecture, typed by the backend's schema through `apiClient`.
// - The schema types the workspace's model loosely (the backend passes the C4 service's model through), so each answer is
//   read as the domain's `ArchitectureWorkspace`, which mirrors the C4 service
import type { components } from "../generated/openapi"
import { apiClient, dataOf } from "../http/request"
import type { ArchitectureOperation, ArchitectureWorkspace } from "@/lib/domain/architecture"

// Architecture writes carry no revision. Structured operations are revalidated
// against the server's current model: one that no longer fits is rejected with a
// 400 and a reason. A source save without a `base` replaces the file with the
// supplied text, whatever it held meanwhile.
const slugPath = (slug: string) => ({ path: { slug } })

async function asWorkspace(answer: Promise<components["schemas"]["WorkspaceResponse"]>): Promise<ArchitectureWorkspace> {
  return await answer as ArchitectureWorkspace
}

/** The whole model: every view, with saved positions applied; empty for a project without an architecture. */
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace> {
  return asWorkspace(dataOf(apiClient.GET("/api/architecture/{slug}", { params: slugPath(slug) })))
}

/** `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their own file, e.g. creating a system. */
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace> {
  return asWorkspace(dataOf(apiClient.POST("/api/architecture/{slug}/ops", { params: slugPath(slug), body: { ops, file } })))
}

/**
 * Replaces `path` with `content`; rejected unless the model then parses without errors.
 * - With `base`, the text `content` was made from, changes the file got since are merged in; an `ApiError` of status 409
 *   when they touch the same lines, nothing is written then
 */
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace> {
  const body = { path, content, base }
  return asWorkspace(dataOf(apiClient.PUT("/api/architecture/{slug}/source", { params: slugPath(slug), body })))
}

/** Adds a source file exactly as named, empty: for writing `.c4` by hand. */
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace> {
  const body = { path, content: "" }
  return asWorkspace(dataOf(apiClient.POST("/api/architecture/{slug}/source", { params: slugPath(slug), body })))
}

/** Deletes the files together, rejected while the remaining files still use what they declare. */
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace> {
  const params = { ...slugPath(slug), query: { path: paths } }
  // keepalive: a deletion committed while the page unloads still reaches the backend
  return asWorkspace(dataOf(apiClient.DELETE("/api/architecture/{slug}/source", { params, keepalive: true })))
}
