// The rules of the system notifications: what counts as news of a session, when it is sent and how it is worded. Pure, the clock comes in.
import { isTurnInProgress, type ThreadStatus } from "@/lib/domain/threads"

export type NewsKind = "waiting" | "failed" | "mergeFailed" | "finished" | "merged"

export interface SessionNews {
  threadId: string
  kind: NewsKind
  arrivedAtMs: number
}

/** News that come within this time of the first go out as one notification. */
export const GATHER_MS = 1_500
/** How long typing holds news that need nothing from the user. */
export const MAX_HOLD_MS = 3 * 60_000
/** How often to look again whether the user still types. */
const TYPING_RECHECK_MS = 1_000

const BODIES: Record<NewsKind, string> = {
  waiting: "Waiting for your answer",
  failed: "Run failed",
  mergeFailed: "Merge failed",
  finished: "Finished",
  merged: "Merged",
}

const needsUser = ({ kind }: SessionNews) => kind === "waiting" || kind === "failed" || kind === "mergeFailed"

/** What a run's change from `before` to `status` tells the user; null for a thread first seen and for a stop of his own. */
export function runNews(before: ThreadStatus | undefined, status: ThreadStatus, isStoppedByUser: boolean): NewsKind | null {
  if (before === undefined || before === status) return null
  if (status === "waiting") return "waiting"
  if (isStoppedByUser) return null
  if (status === "failed") return "failed"
  return status === "idle" && isTurnInProgress(before) ? "finished" : null
}

/** Whether `news` still holds for a session that is now `status`: an answered question or a session at work again is none. */
export function isStillTrue({ kind }: SessionNews, status: ThreadStatus | undefined): boolean {
  if (kind === "waiting" || kind === "failed") return status === kind
  return status === undefined || !isTurnInProgress(status)
}

/** What of `pending` to send now, as one notification, and when to look again; null: not before more arrives. */
export function planNews(pending: readonly SessionNews[], nowMs: number, isTyping: boolean): { due: SessionNews[]; checkInMs: number | null } {
  const isHeld = (news: SessionNews) => isTyping && !needsUser(news) && nowMs - news.arrivedAtMs < MAX_HOLD_MS
  const ready = pending.filter((news) => !isHeld(news))
  if (ready.length === 0) return { due: [], checkInMs: pending.length > 0 ? TYPING_RECHECK_MS : null }

  const gatheredMs = nowMs - Math.min(...ready.map(({ arrivedAtMs }) => arrivedAtMs))
  if (gatheredMs < GATHER_MS) return { due: [], checkInMs: GATHER_MS - gatheredMs }
  const due = [...ready.filter(needsUser), ...ready.filter((news) => !needsUser(news))]
  return { due, checkInMs: due.length < pending.length ? TYPING_RECHECK_MS : null }
}

/** The one notification that tells `due`, in the order given. */
export function wordNews(due: readonly SessionNews[], nameOf: (threadId: string) => string): { title: string; body: string } {
  const [first] = due
  if (due.length === 1) return { title: nameOf(first.threadId), body: BODIES[first.kind] }
  const needingCount = due.filter(needsUser).length
  const title = needingCount === 0 ? `${due.length} sessions are done`
    : needingCount === due.length ? `${due.length} sessions need you`
    : `${needingCount} of ${due.length} sessions ${needingCount === 1 ? "needs" : "need"} you`
  return { title, body: due.map(({ threadId, kind }) => `${nameOf(threadId)}: ${BODIES[kind]}`).join("\n") }
}
