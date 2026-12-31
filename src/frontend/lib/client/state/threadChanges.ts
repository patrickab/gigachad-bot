// Keeps values current that change with a thread: hears which threads changed and paces the reads this causes, among them
// the shared read of the sessions' briefings.
import { pacedRuns, type PacedRuns } from "../streams/pacedRuns"
import { isThreadSocketOpen, observeThreadSocket, type SocketObserver } from "../streams/threadSocket"
import { backendConfigResource } from "./resources"
import { briefingsResource } from "./threadWorkspace"

/** Hold the thread socket for `observer`, whose `onOpen` says that changes may have gone unheard. Returns the stop. */
export function observeThreadChanges(observer: Required<Pick<SocketObserver, "onThreadsChanged" | "onOpen">>): () => void {
  let stopObserving: (() => void) | null = null
  const followHostAccess = () => {
    // Followed, never loaded here: a load without a time bound would keep a hung startup read alive
    const config = backendConfigResource.get()
    if (!config) return
    // The backend refuses the socket to every other login: it would reconnect forever and show the app as reconnecting
    if (!config.host_access) {
      stopObserving?.()
      stopObserving = null
      return
    }
    stopObserving ??= observeThreadSocket(observer, { hold: true })
  }
  const stopFollowing = backendConfigResource.subscribe(() => {
    const wasObserving = stopObserving !== null
    followHostAccess()
    // A thread's own subscription may have opened the socket already: no open follows
    if (!wasObserving && stopObserving && isThreadSocketOpen()) observer.onOpen()
  })
  followHostAccess()
  return () => {
    stopFollowing()
    stopObserving?.()
  }
}

interface ThreadReadOptions {
  /** The least time between two reads that notices or failures cause. */
  restMs: number
  /** Whether a change of these threads concerns the value; without it every change does. */
  isConcerned?: (threadIds: readonly string[]) => boolean
}

/** Run `read` now, after changes of threads, when some may have gone unheard, and again after a rejection; never twice at a time. */
export function readOnThreadChanges(read: () => Promise<unknown>, { restMs, isConcerned = () => true }: ThreadReadOptions): PacedRuns {
  const reads: PacedRuns = pacedRuns(() => read().catch(() => { void reads.ask() }), () => restMs)
  const stopObserving = observeThreadChanges({
    onThreadsChanged: (threadIds) => { if (isConcerned(threadIds)) void reads.ask() },
    onOpen: () => void reads.askAtOnce(),
  })
  void reads.ask()
  return { ...reads, stop: () => { stopObserving(); reads.stop() } }
}

const BRIEFINGS_REST_MS = 5_000

let briefingWatchers = 0
let briefingReads: PacedRuns | null = null

function readBriefings() {
  // A read under way elsewhere may be older than the change
  briefingsResource.invalidate()
  return briefingsResource.load()
}

/** Read the briefings now and keep them current while anything watches; the watcher subscribes to `briefingsResource`. Returns the stop. */
export function watchBriefings(): () => void {
  briefingWatchers += 1
  if (briefingReads) briefingsResource.load().catch(() => { void briefingReads?.ask() })
  else briefingReads = readOnThreadChanges(readBriefings, { restMs: BRIEFINGS_REST_MS })
  return () => {
    briefingWatchers -= 1
    if (briefingWatchers > 0) return
    briefingReads?.stop()
    briefingReads = null
  }
}
