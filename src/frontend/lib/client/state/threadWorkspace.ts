// A thread's factory workspace and its preview (contract thread-workspaces) as one shared resource per thread.
// - Every reader of a thread shares one read and one poll, however many hooks show it; mutations `set` their answer
// - Polls only while watched (`watchThreadWorkspace`, counted per thread): fast while a landing, a review, a follow-up or the
//   preview's start is under way, slow otherwise, never for a thread without a workspace or with an ended one (nothing changes there),
//   except a landed one whose full run is still running (contract workspace-full-run)
// - Timers only, no DOM: the React binding (`features/threads/threadWorkspace.ts`) watches while the page is visible
import type { ThreadWorkspaceState } from "@/lib/domain/threads"
import { readThreadWorkspace } from "../api"
import { resourceFamily, type Resource } from "./resource"

const FAST_POLL_MS = 2_000
const SLOW_POLL_MS = 10_000

const threadWorkspaces = resourceFamily<ThreadWorkspaceState>((threadId, signal) => readThreadWorkspace(threadId, signal))

export function threadWorkspaceResource(threadId: string): Resource<ThreadWorkspaceState> {
  return threadWorkspaces(threadId)
}

/** The wait before the next read of `state`, null when nothing can change without the user acting. */
function pollDelayMs(state: ThreadWorkspaceState | undefined): number | null {
  const workspace = state?.workspace
  if (!workspace) return null
  if (workspace.full_run?.state === "running") return SLOW_POLL_MS
  if (workspace.state === "landed" || workspace.state === "released") return null
  const isActionUnderWay = workspace.state === "landing" || workspace.state === "reviewing" || workspace.follow_up !== null
  const isUnderWay = isActionUnderWay || state?.preview?.state === "starting"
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
  const scheduleNextRead = () => {
    clearTimeout(timer)
    const delayMs = pollDelayMs(resource.get())
    timer = delayMs === null ? undefined : setTimeout(() => { resource.invalidate(); scheduleNextRead() }, delayMs)
  }
  const unsubscribe = resource.subscribe(scheduleNextRead)
  scheduleNextRead()
  return { watchers: 0, stop: () => { clearTimeout(timer); unsubscribe() } }
}

/** Poll the thread's workspace while at least one caller watches it; the returned function ends this caller's watch. */
export function watchThreadWorkspace(threadId: string): () => void {
  const poll = polls.get(threadId) ?? startPoll(threadId)
  polls.set(threadId, poll)
  poll.watchers += 1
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
