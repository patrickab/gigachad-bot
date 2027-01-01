// Watches the user's sessions, also while the page is hidden, and tells what became of their runs and merges.
import { observeSessionThreads, subagentThreadsResource, threadWorkspaceResource, watchThreadWorkspace, type Resource, type ThreadStatus, type ThreadSummary } from "@/lib/client"
import { isTurnInProgress } from "@/lib/domain/threads"
import { mergeFailure } from "@/features/threads/mergeSteps"
import { isJustStoppedByUser } from "@/features/threads/ownInterrupts"
import { workspaceJob } from "@/features/threads/threadWorkspace"
import { readSupervisedWork } from "@/features/threads/useSupervisedWork"
import { runNews, type NewsKind } from "./notificationRules"

/** How long a finished run waits to learn whether its work goes on; afterwards it counts as finished. */
const STANDING_READ_MS = 8_000

interface SessionNewsListener {
  onNews: (thread: ThreadSummary, kind: NewsKind) => void
  /** Every read of the list, before the news it holds. */
  onThreads: (threads: readonly ThreadSummary[]) => void
}

/** A read begun from now on. */
function readAnew<T>(resource: Resource<T>): Promise<T> {
  resource.invalidate()
  return resource.load()
}

const settledWithin = (reads: Promise<unknown>[], limitMs: number) =>
  Promise.race([Promise.allSettled(reads), new Promise((resolve) => { setTimeout(resolve, limitMs) })])

/** Whether subagents or waves of the session still work: they wake it, so its run's end is no end for the user. */
async function isWorkGoingOn(thread: ThreadSummary): Promise<boolean> {
  let hasWaves = false
  let hasSubagents = false
  await settledWithin([
    readAnew(subagentThreadsResource).then((threadIds) => { hasSubagents = threadIds.includes(thread.threadId) }),
    readAnew(threadWorkspaceResource(thread.threadId)),
    ...(thread.isSupervisor ? [readSupervisedWork(thread).then((work) => { hasWaves = Boolean(work?.building || work?.merging) })] : []),
  ], STANDING_READ_MS)
  return hasSubagents || hasWaves
}

/** Tell `listener` what happens to the sessions; returns the stop. */
export function watchSessionNews({ onNews, onThreads }: SessionNewsListener): () => void {
  let threads = new Map<string, ThreadSummary>()
  const workspaceStops = new Map<string, () => void>()
  /** The sessions whose review or merge is under way, its agent's fixes included, each with the stop of its watch. */
  const jobStops = new Map<string, () => void>()

  const endJob = (threadId: string) => {
    jobStops.get(threadId)?.()
    jobStops.delete(threadId)
  }

  const followJob = (threadId: string) => {
    const workspace = threadWorkspaceResource(threadId).get()?.workspace
    const isJobUnderWay = Boolean(workspace && (workspaceJob(workspace) || workspace.follow_up))
    if (isJobUnderWay) {
      if (!jobStops.has(threadId)) jobStops.set(threadId, watchThreadWorkspace(threadId))
      return
    }
    if (!jobStops.has(threadId)) return
    endJob(threadId)
    const thread = threads.get(threadId)
    // A running agent took the result over: the end of its run is the news
    if (!thread || !workspace || isTurnInProgress(thread.status)) return
    if (mergeFailure(workspace)) onNews(thread, "mergeFailed")
    else onNews(thread, workspace.state === "landed" ? "merged" : "finished")
  }

  const followWorkspaces = () => {
    for (const thread of threads.values()) {
      if (thread.archived || workspaceStops.has(thread.threadId)) continue
      workspaceStops.set(thread.threadId, threadWorkspaceResource(thread.threadId).subscribe(() => followJob(thread.threadId)))
    }
    for (const [threadId, stop] of workspaceStops) {
      if (threads.get(threadId)?.archived === false) continue
      stop()
      workspaceStops.delete(threadId)
      endJob(threadId)
    }
  }

  const tellFinished = async (thread: ThreadSummary) => {
    if (await isWorkGoingOn(thread)) return
    if (workspaceStops.has(thread.threadId) && !jobStops.has(thread.threadId)) onNews(thread, "finished")
  }

  const stopObserving = observeSessionThreads((listed) => {
    const before: ReadonlyMap<string, { status: ThreadStatus }> = threads
    threads = new Map(listed.map((thread) => [thread.threadId, thread]))
    followWorkspaces()
    onThreads(listed)
    for (const thread of listed) {
      const kind = runNews(before.get(thread.threadId)?.status, thread.status, isJustStoppedByUser(thread.threadId))
      if (kind === "finished") void tellFinished(thread)
      else if (kind) onNews(thread, kind)
    }
  })

  return () => {
    stopObserving()
    workspaceStops.forEach((stop) => stop())
    workspaceStops.clear()
    jobStops.forEach((stop) => stop())
    jobStops.clear()
  }
}
