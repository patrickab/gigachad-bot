// What a session needs from the user, for the sidebar's inbox: its groups, their order, and that order held still.
import { sessionStatusMark, useSessionRows } from "@/features/threads/threadSessions"
import { useSessionStandings } from "@/features/threads/sessionStandings"
import { useUnmergedThreads } from "@/features/threads/threadWorkspace"
import type { SessionRow, SessionStatus } from "@/lib/client"

/** How long after its last activity, or after the user last read it, a session stays in the inbox without another reason to. */
export const RECENT_MS = 8 * 60 * 60_000

export const INBOX_GROUPS = ["Needs you", "Done", "Running", "Pinned", "Recent"] as const
export type InboxGroup = typeof INBOX_GROUPS[number]

/**
 * - Reviews, merges, waves and subagents run without the user, so they count as running
 * - Finished work is done until it is read, however old, then recent
 */
export function inboxGroup(status: SessionStatus, pinned: boolean): InboxGroup {
  const state = sessionStatusMark(status)?.state
  if (state === "needsYou") return "Needs you"
  if (state === "working" || state === "merging" || state === "pending") return "Running"
  if (status.unread) return "Done"
  return pinned ? "Pinned" : "Recent"
}

export function needOf(status: SessionStatus): string | null {
  if (status.waiting) return "Waits for your answer"
  if (status.failed) return "The last turn failed"
  return status.mergeFailure ? `Merge failed: ${status.mergeFailure}` : null
}

export function isInboxDue(row: SessionRow, status: SessionStatus, isUnmerged: boolean, now: number): boolean {
  const group = inboxGroup(status, row.pinned)
  const lastTouchedAt = Math.max(Date.parse(row.updatedAt), status.readAt ?? 0)
  return group !== "Recent" || isUnmerged || now - lastTouchedAt < RECENT_MS
}

/** The sessions of each group, by key and in order. */
export type InboxArrangement = ReadonlyMap<InboxGroup, readonly string[]>

/**
 * Sorts `rows` into the groups, keeping their order within each.
 *
 * With `held`, an arrangement the user points at, nothing moves: its rows stay where they are, and new ones follow at the end.
 */
export function arrangeInbox(rows: readonly SessionRow[], groupOf: (row: SessionRow) => InboxGroup, held: InboxArrangement | null = null): InboxArrangement {
  if (!held) {
    const groups = Map.groupBy(rows, groupOf)
    return new Map(INBOX_GROUPS.flatMap((group) => {
      const members = groups.get(group)
      return members ? [[group, members.map((row) => row.key)] as const] : []
    }))
  }
  const listed = new Set(rows.map((row) => row.key))
  const heldKeys = new Set([...held.values()].flat())
  const added = rows.filter((row) => !heldKeys.has(row.key)).map((row) => row.key)
  const lastGroup = [...held.keys()].at(-1)
  return new Map([...held].map(([group, keys]) => [group, [...keys.filter((key) => listed.has(key)), ...(group === lastGroup ? added : [])]]))
}

/** Every session with its status, merges and factory work included. */
export function useInboxSessions() {
  const { rows: listed } = useSessionRows()
  const { statusOf, workspaces } = useSessionStandings(listed)
  const unmerged = useUnmergedThreads()
  return { listed, statusOf, workspaces, unmerged }
}
