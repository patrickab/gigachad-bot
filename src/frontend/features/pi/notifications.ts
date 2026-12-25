/**
 * System notifications for agent thread runs, started once by `AppShell` (port of omp-web's notification rules, MIT,
 * `~/git/ompweb_original/docs/specs/2026-10-06-notifications-design.md`).
 *
 * - Runs are seen as status changes between reads of the user's thread list (`observeSessionThreads`): a thread first seen
 *   raises nothing; running or waiting -> idle is "Finished", -> waiting "Waiting for your answer", -> failed "Run failed".
 *   The list carries no abort flag, so an interrupted run notifies "Finished" like any other
 * - In-page only (Notification API), no Web Push. Permission is asked on the first event that would notify
 * - Nothing for the thread the frontmost tab shows while the page is visible; that thread is marked read instead
 * - Tag `<threadId>:<type>`: a repeat replaces the previous notification (in the browser). Clicking one focuses the window and opens the thread,
 *   in its tab or a new one
 */
import { markThreadRead, observeSessionThreads, type ThreadStatus, type ThreadSummary } from "@/lib/client"
import { isTurnInProgress } from "@/lib/domain/threads"

export type ThreadRunEventType = "settled" | "waiting" | "failed"

export interface ThreadRunEvent {
  thread: ThreadSummary
  type: ThreadRunEventType
}

/** What the notifications need from the tabs. */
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

/** The run events between two reads: `previous` statuses by thread id, `threads` the new read. */
export function threadRunEvents(previous: ReadonlyMap<string, ThreadStatus>, threads: readonly ThreadSummary[]): ThreadRunEvent[] {
  const events: ThreadRunEvent[] = []
  for (const thread of threads) {
    const { status } = thread
    const before = previous.get(thread.threadId)
    if (before === undefined || before === status) continue
    if (status === "waiting") events.push({ thread, type: "waiting" })
    else if (status === "failed") events.push({ thread, type: "failed" })
    else if (status === "idle" && isTurnInProgress(before)) events.push({ thread, type: "settled" })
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

/** Close `notification` where possible: the desktop app's shim (tauri-plugin-notification) returns ones without `close`. */
function dismiss(notification: Notification) {
  notification.close?.()
}

/** Notify about the runs of the user's threads; returns the stop. */
export function startPiNotifications(tabs: PiNotificationTabs): () => void {
  const shown = new Map<string, Notification>()
  let statuses = new Map<string, ThreadStatus>()

  const show = async ({ thread, type }: ThreadRunEvent) => {
    if (!(await allowed()) || inView(tabs, thread.threadId)) return
    const tag = `${thread.threadId}:${type}`
    const previous = shown.get(tag)
    if (previous) dismiss(previous)
    const notification = new Notification(tabs.titleOf(thread.threadId) ?? (thread.title || "Pi"), { body: BODIES[type], tag })
    shown.set(tag, notification)
    notification.onclick = () => {
      window.focus()
      tabs.open(thread)
      dismiss(notification)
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
      if (!inView(tabs, event.thread.threadId)) void show(event)
    }
  })

  // Coming back to the page reads the thread in view
  document.addEventListener("visibilitychange", readInView)

  return () => {
    stopObserving()
    document.removeEventListener("visibilitychange", readInView)
    for (const notification of shown.values()) dismiss(notification)
  }
}
