// Shared values about threads' factory work: each thread's workspace with its preview, polled while a view watches it,
// the threads with unmerged work, the threads whose subagents still work, and the last report of each thread.
import type { Briefing, Subagent, SubagentReport, ThreadWorkspaceState } from "@/lib/domain/threads"
import { fetchBriefings, readSubagentReport, readSubagentThreads, readThreadSubagents, readThreadWorkspace, readUnmergedThreads } from "../api"
import { createResource, resourceFamily } from "./resource"
import { KEEP_EQUAL } from "./resources"

const FAST_POLL_MS = 2_000
const SLOW_POLL_MS = 10_000

/** The workspace and preview of each thread, by its id. */
export const threadWorkspaceResource = resourceFamily<ThreadWorkspaceState>(
  (threadId, signal) => readThreadWorkspace(threadId, signal),
  KEEP_EQUAL,
)

/** The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. */
export const unmergedThreadsResource = createResource<string[]>(
  (signal) => readUnmergedThreads(signal),
  KEEP_EQUAL,
)

/** The ids of the threads whose subagents still work. */
export const subagentThreadsResource = createResource<string[]>(
  (signal) => readSubagentThreads(signal),
  KEEP_EQUAL,
)

/** The subagents each thread started, by its id. */
export const threadSubagentsResource = resourceFamily<Subagent[]>(
  (threadId, signal) => readThreadSubagents(threadId, signal),
  KEEP_EQUAL,
)

/** The whole report of a completed subagent, by `<thread id>/<subagent id>`. */
export const subagentReportResource = resourceFamily<SubagentReport>((key, signal) => {
  const [threadId = "", subagentId = ""] = key.split("/")
  return readSubagentReport(threadId, subagentId, signal)
})

/** The last report of each thread that has one, by its id. */
export const briefingsResource = createResource<Record<string, Briefing>>(
  (signal) => fetchBriefings(signal),
  KEEP_EQUAL,
)

/** How long an archive waits for a fresh answer before it goes by the last one. */
const UNMERGED_CHECK_MS = 3_000

/** Whether the thread's workspace holds work not merged yet, read anew. After a failed or slow read the last answer counts, false without one. */
export async function holdsUnmergedWork(threadId: string): Promise<boolean> {
  const threadIds = await unmergedThreadsResource.load(AbortSignal.timeout(UNMERGED_CHECK_MS)).catch(() => unmergedThreadsResource.get())
  return threadIds?.includes(threadId) ?? false
}

/** The wait before the next read of `state` (undefined: not read yet), null when nothing can change without the user acting. */
function pollDelayMs(state: ThreadWorkspaceState | undefined): number | null {
  if (!state) return SLOW_POLL_MS
  const { workspace } = state
  if (!workspace) return null
  if (workspace.full_run?.state === "running" || workspace.review_rounds.some((round) => round.is_summarizing)) return FAST_POLL_MS
  // The thread's next message replaces an ended workspace
  if (workspace.state === "landed" || workspace.state === "released") return SLOW_POLL_MS
  const isActionUnderWay = workspace.state === "landing" || workspace.state === "reviewing" || workspace.follow_up !== null
  const isUnderWay = isActionUnderWay || state.preview?.state === "starting"
  return isUnderWay ? FAST_POLL_MS : SLOW_POLL_MS
}

interface Poll {
  watchers: number
  stop: () => void
}

const polls = new Map<string, Poll>()

function startPoll(threadId: string): Poll {
  const resource = threadWorkspaceResource(threadId)
  let timer: ReturnType<typeof setTimeout> | undefined
  // Schedules the next read by itself, as an unchanged answer notifies nobody
  const readAgain = () => {
    resource.reread()
    scheduleNextRead()
  }
  const scheduleNextRead = () => {
    clearTimeout(timer)
    const delayMs = pollDelayMs(resource.get())
    timer = delayMs === null ? undefined : setTimeout(readAgain, delayMs)
  }
  const unsubscribe = resource.subscribe(scheduleNextRead)
  scheduleNextRead()
  return { watchers: 0, stop: () => { clearTimeout(timer); unsubscribe() } }
}

/** Read the thread's workspace, then poll it while at least one caller watches it; the returned function ends this caller's watch. */
export function watchThreadWorkspace(threadId: string): () => void {
  const poll = polls.get(threadId) ?? startPoll(threadId)
  polls.set(threadId, poll)
  poll.watchers += 1
  const resource = threadWorkspaceResource(threadId)
  // A workspace may have been created after a read under way began, and the poll rests once that answers none
  resource.invalidate()
  resource.reread()
  let isWatching = true
  return () => {
    if (!isWatching) return
    isWatching = false
    poll.watchers -= 1
    if (poll.watchers > 0) return
    poll.stop()
    polls.delete(threadId)
  }
}
