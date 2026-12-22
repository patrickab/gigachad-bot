// A thread's factory workspace and its live preview (`backend/routes/thread_workspace.py`, contract thread-workspaces).
// - Every route answers the thread's whole `ThreadWorkspaceState`, typed by the backend's schema through `apiClient`
// - A refusal throws `ApiError`: 409 for a thread without a workspace, the factory's `code` and `message` for its refusals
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

/** Start the preview of the thread's open workspace, as a tab coming to the front does. */
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/select", { params: { path: { thread_id: threadId } } }))
}
