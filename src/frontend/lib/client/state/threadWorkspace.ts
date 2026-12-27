// A thread's factory workspace and its preview (contract thread-workspaces) as one shared resource per thread.
// - Every reader of a thread shares one read and one poll, however many hooks show it; mutations `set` their answer
// - Polls only while watched (`watchThreadWorkspace`, counted per thread): fast while a landing, a review, a follow-up or the
//   preview's start is under way, slow otherwise and after a failed first read, never for a thread without a workspace;
//   an ended one is polled because the next message replaces it, a landed one for its full run too (contract workspace-full-run)
// - Every new watcher reads at once, whatever is held: a tab coming to the front sees the current state although the inbox
//   already watches the thread, whose poll may rest because it had no workspace
// - An unchanged answer notifies nobody, so the poll schedules its next read itself
// - Timers only, no DOM: the React binding (`features/threads/threadWorkspace.ts`) watches while the thread is in view
import type { ThreadWorkspaceState } from "@/lib/domain/threads"
import { readSubagentThreads, readThreadWorkspace, readUnmergedThreads } from "../api"
import { createResource, HUNG_REQUEST_MS, resourceFamily } from "./resource"

const FAST_POLL_MS = 2_000
const SLOW_POLL_MS = 10_000

/** The workspace and preview of each thread, by its id. */
export const threadWorkspaceResource = resourceFamily<ThreadWorkspaceState>(
  (threadId, signal) => readThreadWorkspace(threadId, signal),
  { same: (current, next) => JSON.stringify(current) === JSON.stringify(next) },
)

/** The ids of the threads whose workspace holds work not merged yet, also once its worktree was released. */
export const unmergedThreadsResource = createResource<string[]>(
  (signal) => readUnmergedThreads(signal),
  { same: (current, next) => JSON.stringify(current) === JSON.stringify(next) },
)

/** The ids of the threads whose subagents still work. */
export const subagentThreadsResource = createResource<string[]>(
  (signal) => readSubagentThreads(signal),
  { same: (current, next) => JSON.stringify(current) === JSON.stringify(next) },
)

/** How long an archive waits for a fresh answer before it goes by the last one. */
const UNMERGED_CHECK_MS = 3_000

/** Whether the thread's workspace holds work not merged yet, read anew; a failed or slow read answers from the last one, false without one. */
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

function readNow(threadId: string) {
  const resource = threadWorkspaceResource(threadId)
  resource.invalidate()
  // `invalidate` reads nothing for a value never loaded, e.g. after a failed first read; `load` joins the read it began.
  resource.load().catch(() => {})
}

function startPoll(threadId: string): Poll {
  const resource = threadWorkspaceResource(threadId)
  let timer: ReturnType<typeof setTimeout> | undefined
  /** When the read this poll waits for began, null while it waits for none. */
  let waitingSince: number | null = null
  // Waits for a read under way: `invalidate` would drop its answer, so on a busy host none would ever arrive.
  // Only a hung one is given up, which `invalidate` aborts and sends again.
  const readAgain = () => {
    if (waitingSince === null) {
      waitingSince = Date.now()
      resource.load().catch(() => {}).finally(() => { waitingSince = null })
    } else if (Date.now() - waitingSince >= HUNG_REQUEST_MS) {
      waitingSince = Date.now()
      resource.invalidate()
    }
  }
  const scheduleNextRead = () => {
    clearTimeout(timer)
    const delayMs = pollDelayMs(resource.get())
    timer = delayMs === null ? undefined : setTimeout(() => { readAgain(); scheduleNextRead() }, delayMs)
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
  readNow(threadId)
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
