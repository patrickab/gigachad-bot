// Calls to the architecture routes: read and edit a project's diagram model and its source files. Every write answers the whole model.
import type { components } from "../generated/openapi"
import { apiClient, dataOf } from "../http/request"
import type { ArchitectureOperation, ArchitectureWorkspace } from "@/lib/domain/architecture"

const slugPath = (slug: string) => ({ path: { slug } })

/** The schema leaves the model of a workspace untyped. */
async function asWorkspace(answer: Promise<components["schemas"]["WorkspaceResponse"]>): Promise<ArchitectureWorkspace> {
  return await answer as ArchitectureWorkspace
}

/** The whole model: every view, with saved positions applied; empty for a project without an architecture. */
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace> {
  return asWorkspace(dataOf(apiClient.GET("/api/architecture/{slug}", { params: slugPath(slug) })))
}

/**
 * Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it.
 * `file` is where new top-level elements are written, null for operations that name their own file.
 */
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace> {
  return asWorkspace(dataOf(apiClient.POST("/api/architecture/{slug}/ops", { params: slugPath(slug), body: { ops, file } })))
}

/**
 * Replaces `path` with `content`; rejected unless the model then parses without errors.
 * - With `base`, the text `content` was made from, changes the file got since are merged in; rejects with ApiError 409,
 *   without writing, when they touch the same lines
 * - Without `base` the file is overwritten whatever it holds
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
