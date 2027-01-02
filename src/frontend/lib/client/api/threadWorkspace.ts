// Calls to a thread's workspace, the branch and folder it works in, and its preview.
// They reject with ApiError 409 for a thread without one, and with the factory's `code` and `message` for its refusals.
import type { BranchChanges, DiffStart } from "@/lib/domain/files"
import type { Subagent, SubagentReport, ThreadId, ThreadWorkspaceState } from "@/lib/domain/threads"
import type { components } from "../generated/openapi"
import { apiClient, dataOf, type ApiInit } from "../http/request"

/** The states that differ from the held ones, why a thread could not be read, and the threads to read one by one. */
export type ThreadWorkspaceChanges = components["schemas"]["WorkspaceChanges"]

const threadParams = (threadId: ThreadId) => ({ path: { thread_id: threadId } })

/** The thread's workspace and its preview's status; never starts a preview. */
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/workspace", { params: threadParams(threadId), signal }))
}

/** Read the workspaces of many threads; `versions` names by thread the version of the state the caller holds, null for an unknown one. */
export function readThreadWorkspaceChanges(versions: Record<ThreadId, string | null>, signal?: AbortSignal): Promise<ThreadWorkspaceChanges> {
  // A read despite its method, so it is safe to repeat
  const init: ApiInit = { signal, retryOffline: true }
  return dataOf(apiClient.POST("/api/threads/workspaces", { ...init, body: { versions } }))
}

/** The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included; `threadId` asks for that one alone. */
export function readUnmergedThreads(signal?: AbortSignal, threadId?: ThreadId): Promise<ThreadId[]> {
  return dataOf(apiClient.GET("/api/threads/unmerged", { params: { query: { threadId: threadId === undefined ? undefined : [threadId] } }, signal }))
}

/** The ids of the user's threads whose background subagents still work, also while the thread itself is idle. */
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]> {
  return dataOf(apiClient.GET("/api/threads/subagents", { signal }))
}

/** The subagents the thread started, oldest first, ended ones included. */
export function readThreadSubagents(threadId: ThreadId, signal?: AbortSignal): Promise<Subagent[]> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/subagents", { params: threadParams(threadId), signal }))
}

export function readSubagentReport(threadId: ThreadId, subagentId: string, signal?: AbortSignal): Promise<SubagentReport> {
  const params = { path: { thread_id: threadId, subagent_id: subagentId } }
  return dataOf(apiClient.GET("/api/threads/{thread_id}/subagents/{subagent_id}/report", { params, signal }))
}

export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/review", { params: threadParams(threadId) }))
}

/** Land the thread's workspace on its target branch. */
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/land", { params: threadParams(threadId) }))
}

/** Merge the workspace again after a failed merge, checks included. */
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/retry", { params: threadParams(threadId) }))
}

/** Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed. */
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/rename", { params: threadParams(threadId), body: { branch } }))
}

/** Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the development data. */
export function selectThreadPreview(threadId: ThreadId, hasFreshData = false): Promise<ThreadWorkspaceState> {
  const params = { ...threadParams(threadId), query: { fresh_data: hasFreshData } }
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/select", { params }))
}

/** Count the running preview as used, so the backend does not stop it as idle; starts nothing. */
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/keep", { params: threadParams(threadId) }))
}

/** Stop the preview until the user or the agent opens it again. */
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState> {
  return dataOf(apiClient.POST("/api/threads/{thread_id}/workspace/preview/stop", { params: threadParams(threadId) }))
}

/** The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. */
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges> {
  return dataOf(apiClient.GET("/api/threads/{thread_id}/workspace/diff", { params: { ...threadParams(threadId), query: { since } } }))
}
