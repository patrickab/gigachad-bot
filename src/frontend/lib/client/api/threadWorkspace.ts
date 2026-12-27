// A thread's factory workspace and its live preview (`backend/routes/thread_workspace.py`, contract thread-workspaces).
// - Every route but the diff answers the thread's whole `ThreadWorkspaceState`, typed by the backend's schema through `apiClient`
// - A refusal throws `ApiError`: 409 for a thread without a workspace, the factory's `code` and `message` for its refusals
import type { BranchChanges, DiffStart } from "@/lib/domain/files"
import type { ThreadId, ThreadWorkspaceState } from "@/lib/domain/threads"
import { apiClient, dataOf } from "../http/request"

/** The thread's workspace and its preview's status; never starts a preview. */
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/workspace", { params: { path: { thread_id: threadId } }, signal }))
}

/** The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included. */
export function readUnmergedThreads(signal?: AbortSignal): Promise<ThreadId[]> {
  return dataOf(apiClient.GET("/api/threads/unmerged", { signal }))
}

/** The ids of the user's threads whose subagents (the factory's scouts and explainers) still work, also while the thread itself is idle. */
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]> {
  return dataOf(apiClient.GET("/api/threads/subagents", { signal }))
}

/** Start the review of the thread's workspace. */
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/review", { params: { path: { thread_id: threadId } } }))
}

/** Land the thread's workspace on its target branch. */
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/land", { params: { path: { thread_id: threadId } } }))
}

/** Merge the workspace again after a failed merge, checks included. */
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/retry", { params: { path: { thread_id: threadId } } }))
}

/** Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed. */
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/rename", { params: { path: { thread_id: threadId } }, body: { branch } }))
}

/** Start the preview of the thread's open workspace: the user opens it. */
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/select", { params: { path: { thread_id: threadId } } }))
}

/** Count the running preview as used, so the backend does not stop it as idle; starts nothing. */
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/keep", { params: { path: { thread_id: threadId } } }))
}

/** Stop the preview until the user or the agent opens it again. */
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/stop", { params: { path: { thread_id: threadId } } }))
}

/** The workspace's code, uncommitted changes included, against where its branch left the target; shaped like a factory task's diff. */
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/workspace/diff", { params: { path: { thread_id: threadId }, query: { since } } }))
}
