// A thread's factory workspace and its live preview (`backend/routes/thread_workspace.py`, contract thread-workspaces).
// - Every route but the diff answers the thread's whole `ThreadWorkspaceState`, typed by the backend's schema through `apiClient`
// - A refusal throws `ApiError`: 409 for a thread without a workspace, the factory's `code` and `message` for its refusals
import type { FactoryTaskDiff } from "@/lib/domain/factory"
import type { ThreadId, ThreadWorkspaceState } from "@/lib/domain/threads"
import { apiClient, dataOf } from "../http/request"

/** The thread's workspace and its preview's status; never starts a preview. */
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/workspace", { params: { path: { thread_id: threadId } }, signal }))
}

/** Start the review of the thread's workspace. */
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/review", { params: { path: { thread_id: threadId } } }))
}

/** Land the thread's workspace on its target branch. */
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/land", { params: { path: { thread_id: threadId } } }))
}

/** Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed. */
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/rename", { params: { path: { thread_id: threadId } }, body: { branch } }))
}

/** Start the preview of the thread's open workspace, as a tab coming to the front does. */
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/select", { params: { path: { thread_id: threadId } } }))
}

/** The workspace's code, uncommitted changes included, against where its branch left the target; shaped like a factory task's diff. */
export function readThreadWorkspaceDiff(threadId: ThreadId): Promise<FactoryTaskDiff> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/workspace/diff", { params: { path: { thread_id: threadId } } }))
}
