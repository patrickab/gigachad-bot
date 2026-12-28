/**
 * System notifications when a run of one of the user's agent threads finishes, waits or fails (port of omp-web's notification rules, MIT).
 * The thread in view raises none and is marked read instead.
 */
import { markThreadRead, observeSessionThreads, type ThreadStatus, type ThreadSummary } from "@/lib/client"
import { isTurnInProgress } from "@/lib/domain/threads"
import { platform } from "@/lib/platform"

export type ThreadRunEventType = "settled" | "waiting" | "failed"

export interface ThreadRunEvent {
  thread: ThreadSummary
  type: ThreadRunEventType
}

export interface PiNotificationTabs {
  /** The thread the frontmost tab shows, null when it shows none. */
  activeThread: () => string | null
  /** The own title of the tab showing `threadId`, null when it has none or no tab shows the thread. */
  titleOf: (threadId: string) => string | null
  /** Bring the tab showing `thread` to the front, a new one when none does. */
  open: (thread: ThreadSummary) => void
}

const BODIES: Record<ThreadRunEventType, string> = {
  settled: "Finished",
  waiting: "Waiting for your answer",
  failed: "Run failed",
}

const EVENT_TYPES = Object.keys(BODIES) as ThreadRunEventType[]

function notificationTag(threadId: string, type: ThreadRunEventType): string {
  return `${threadId}:${type}`
}

function closeThreadNotifications(threadId: string) {
  for (const type of EVENT_TYPES) platform.closeNotification(notificationTag(threadId, type))
}

/** The run events between two reads of the thread list; a thread first seen raises none. */
export function threadRunEvents(previous: ReadonlyMap<string, ThreadStatus>, threads: readonly ThreadSummary[]): ThreadRunEvent[] {
  const events: ThreadRunEvent[] = []
  for (const thread of threads) {
    const { status } = thread
    const before = previous.get(thread.threadId)
    if (before === undefined || before === status) continue
    if (status === "waiting") events.push({ thread, type: "waiting" })
    else if (status === "failed") events.push({ thread, type: "failed" })
    // The list carries no abort flag, so an interrupted run counts as finished too
    else if (status === "idle" && isTurnInProgress(before)) events.push({ thread, type: "settled" })
  }
  return events
}

function isInView(tabs: PiNotificationTabs, threadId: string): boolean {
  return document.visibilityState === "visible" && tabs.activeThread() === threadId
}

/** Notify about the runs of the user's threads; returns the stop. */
export function startPiNotifications(tabs: PiNotificationTabs): () => void {
  let statuses = new Map<string, ThreadStatus>()

  const show = ({ thread, type }: ThreadRunEvent) =>
    platform.notify(tabs.titleOf(thread.threadId) ?? (thread.title || "Pi"), {
      body: BODIES[type],
      tag: notificationTag(thread.threadId, type),
      onClick: () => tabs.open(thread),
      isObsolete: () => isInView(tabs, thread.threadId),
    })

  // The thread in view stays read: every read may carry a newer `updatedAt`
  const readInView = () => {
    const threadId = tabs.activeThread()
    if (!threadId || document.visibilityState !== "visible") return
    markThreadRead(threadId)
    closeThreadNotifications(threadId)
  }

  const stopObserving = observeSessionThreads((threads) => {
    const events = threadRunEvents(statuses, threads)
    statuses = new Map(threads.map((thread) => [thread.threadId, thread.status]))
    readInView()
    for (const event of events) {
      if (!isInView(tabs, event.thread.threadId)) void show(event)
    }
  })

  document.addEventListener("visibilitychange", readInView)

  return () => {
    stopObserving()
    document.removeEventListener("visibilitychange", readInView)
    for (const threadId of statuses.keys()) closeThreadNotifications(threadId)
  }
}
