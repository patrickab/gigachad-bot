// Git worktree and diff routes of mounted file roots, typed by the backend's schema through `apiClient`.
import { apiClient, dataOf } from "../http/request"
import type { components } from "../generated/openapi"
import type { RootDiffFiles, RootFile, WorktreeList } from "@/lib/domain/files"

/** The clone's worktrees, with counts for those the sidebar shows; `checkout` names the selected one. */
export async function fetchWorktrees(root: string, checkout?: string): Promise<WorktreeList> {
  return dataOf(apiClient.GET("/api/fileroots/worktrees", { params: { query: { root, checkout } } }))
}

/** Pull `base`, then branch worktree `name` off it, returns the new worktree's path. */
export async function createWorktree(root: string, name: string, base: string): Promise<RootFile> {
  return dataOf(apiClient.POST("/api/fileroots/worktrees", { body: { root, name, base } }))
}

/** Open the inferred default branch without pulling or switching the main checkout. */
export async function openDefaultWorktree(root: string): Promise<RootFile> {
  return dataOf(apiClient.POST("/api/fileroots/worktrees/default", { body: { root } }))
}

// keepalive on the deletions below: a deletion committed while the page unloads still reaches the backend

/** Throws ApiError 409 when the worktree holds uncommitted changes and `force` is off. */
export async function removeWorktree(root: string, path: string, force = false): Promise<void> {
  await dataOf(apiClient.DELETE("/api/fileroots/worktrees", { params: { query: { root, path, force } }, keepalive: true }))
}

/** Throws ApiError 409 when the branch is not fully merged and `force` is off. */
export async function deleteWorktreeBranch(root: string, branch: string, force = false): Promise<void> {
  const query = { root, branch, force }
  await dataOf(apiClient.DELETE("/api/fileroots/worktrees/branch", { params: { query }, keepalive: true }))
}

/** Files of the git working tree at a mounted root that differ from HEAD. */
export async function fetchRootDiffFiles(root: string, counts = true): Promise<RootDiffFiles> {
  // The backend sends every file's counts, null without a text diff; the schema marks them optional
  const changes = dataOf(apiClient.GET("/api/fileroots/diff/files", { params: { query: { root, counts } } }))
  return changes as Promise<RootDiffFiles>
}

/** Unified patch of one changed file, `supported` is false for binary or oversized files. */
export async function fetchRootFileDiff(root: string, path: string): Promise<components["schemas"]["FileDiffResponse"]> {
  return dataOf(apiClient.GET("/api/fileroots/diff", { params: { query: { root, path } } }))
}

export async function fetchRootDiffContent(root: string, path: string): Promise<{ base_content: string; content: string }> {
  return dataOf(apiClient.GET("/api/fileroots/diff/content", { params: { query: { root, path } } }))
}
