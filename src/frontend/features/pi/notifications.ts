/**
 * System notifications for agent thread runs, started once by `AppShell` (port of omp-web's notification rules, MIT,
 * `~/git/ompweb_original/docs/specs/2026-10-06-notifications-design.md`).
 *
 * - Runs are seen as status changes between reads of the user's thread list (`observeSessionThreads`): a thread first seen
 *   raises nothing; running or waiting -> idle is "Finished", -> waiting "Waiting for your answer", -> failed "Run failed".
 *   The list carries no abort flag, so an interrupted run notifies "Finished" like any other
 * - In-page only (Notification API), no Web Push. Permission is asked on the first event that would notify
 * - Nothing for the thread the frontmost tab shows while the page is visible; that thread is marked read instead
 * - Tag `<threadId>:<type>`: a repeat replaces the previous notification. Clicking one focuses the window and the thread's tab
 */
import { markThreadRead, observeSessionThreads } from "@/features/threads/threadSessions"
import type { ThreadStatus, ThreadSummary } from "@/features/threads/types"

export type ThreadRunEventType = "settled" | "waiting" | "failed"

export interface ThreadRunEvent {
  threadId: string
  type: ThreadRunEventType
}

/** What the notifications need from the tabs. */
export interface PiNotificationTabs {
  /** The thread the frontmost tab shows, null when it shows none. */
  activeThread: () => string | null
  /** The title of the tab showing `threadId`, null when no tab shows it. */
  titleOf: (threadId: string) => string | null
  /** Bring the tab showing `threadId` to the front. */
  open: (threadId: string) => void
}

const BODIES: Record<ThreadRunEventType, string> = {
  settled: "Finished",
  waiting: "Waiting for your answer",
  failed: "Run failed",
}

const isBusy = (status: ThreadStatus | undefined) => status === "running" || status === "waiting"

/** The run events between two reads: `previous` statuses by thread id, `threads` the new read. */
export function threadRunEvents(previous: ReadonlyMap<string, ThreadStatus>, threads: readonly ThreadSummary[]): ThreadRunEvent[] {
  const events: ThreadRunEvent[] = []
  for (const { threadId, status } of threads) {
    const before = previous.get(threadId)
    if (before === undefined || before === status) continue
    if (status === "waiting") events.push({ threadId, type: "waiting" })
    else if (status === "failed") events.push({ threadId, type: "failed" })
    else if (status === "idle" && isBusy(before)) events.push({ threadId, type: "settled" })
  }
  return events
}

/** Whether `threadId` is in view: the page is visible and its frontmost tab shows it. */
function inView(tabs: PiNotificationTabs, threadId: string): boolean {
  return document.visibilityState === "visible" && tabs.activeThread() === threadId
}

let asking: Promise<NotificationPermission> | null = null

/** Whether notifications may show, asking once while the user has not decided. */
async function allowed(): Promise<boolean> {
  if (typeof Notification === "undefined") return false
  if (Notification.permission === "default") {
    asking ??= Notification.requestPermission().finally(() => { asking = null })
    await asking
  }
  return Notification.permission === "granted"
}

/** Notify about the runs of the user's threads; returns the stop. */
export function startPiNotifications(tabs: PiNotificationTabs): () => void {
  const shown = new Map<string, Notification>()
  let statuses = new Map<string, ThreadStatus>()

  const show = async (event: ThreadRunEvent) => {
    if (!(await allowed()) || inView(tabs, event.threadId)) return
    const tag = `${event.threadId}:${event.type}`
    shown.get(tag)?.close()
    const notification = new Notification(tabs.titleOf(event.threadId) ?? "Pi", { body: BODIES[event.type], tag })
    shown.set(tag, notification)
    notification.onclick = () => {
      window.focus()
      tabs.open(event.threadId)
      notification.close()
    }
    notification.onclose = () => {
      if (shown.get(tag) === notification) shown.delete(tag)
    }
  }

  // The thread in view stays read: every read may carry a newer `updatedAt`
  const readInView = () => {
    const threadId = tabs.activeThread()
    if (threadId && document.visibilityState === "visible") markThreadRead(threadId)
  }

  const stopObserving = observeSessionThreads((threads) => {
    const events = threadRunEvents(statuses, threads)
    statuses = new Map(threads.map((thread) => [thread.threadId, thread.status]))
    readInView()
    for (const event of events) {
      if (!inView(tabs, event.threadId)) void show(event)
    }
  })

  // Coming back to the page reads the thread in view
  document.addEventListener("visibilitychange", readInView)

  return () => {
    stopObserving()
    document.removeEventListener("visibilitychange", readInView)
    for (const notification of shown.values()) notification.close()
  }
}
