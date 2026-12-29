// Builders of agent-thread records for tests: a thread's summary, its transcript items and an open workspace.
import type { ThreadSummary, ThreadWorkspace, TranscriptItem } from "@/lib/domain/threads"

export const AT = "2026-01-01T00:00:00Z"

export function threadSummary(threadId: string, overrides: Partial<ThreadSummary> = {}): ThreadSummary {
  return {
    threadId, title: null, cwd: "/w/repo", harness: "pi-bare", model: { harness: "pi-bare", model: "anthropic/claude", thinking: "medium" }, role: null,
    createdAt: AT, updatedAt: AT, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null, ...overrides,
  }
}

export function userItem(id: string, turn: string, text: string): TranscriptItem {
  return { id, turn, at: AT, type: "user", content: [{ type: "text", text }] }
}

export function assistantItem(id: string, turn: string, text: string): TranscriptItem {
  return { id, turn, at: AT, type: "assistant", text }
}

/** A workspace with nothing to take over, land or review. */
export function openWorkspace(overrides: Partial<ThreadWorkspace> = {}): ThreadWorkspace {
  return {
    id: "w1", title: "Session", repo: "/w/repo", branch: "ws/session", target: "master", path: "/w/worktrees/repo/1",
    state: "open", behind: 0, conflict: null, last_land: null, review: null, review_rounds: [], follow_up: null,
    has_uncommitted_changes: false, has_unmerged_work: false, ...overrides,
  }
}
