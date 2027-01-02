/**
 * System notifications when a session of the user needs him or finished its work (rules in `notificationRules.ts`).
 * The session in view raises none and is marked read instead.
 */
import { markThreadRead, type ThreadSummary } from "@/lib/client"
import { platform } from "@/lib/platform"
import { watchComposerTyping } from "./composerTyping"
import { isStillTrue, planNews, wordNews, type SessionNews } from "./notificationRules"
import { watchSessionNews } from "./sessionNews"

export interface PiNotificationTabs {
  /** The thread the frontmost tab shows, null when it shows none. */
  activeThread: () => string | null
  /** The own title of the tab showing `threadId`, null when it has none or no tab shows the thread. */
  titleOf: (threadId: string) => string | null
  /** Bring the tab showing `thread` to the front, a new one when none does. */
  open: (thread: ThreadSummary) => void
}

const tagOf = (news: readonly SessionNews[]) => news.map(({ threadId, kind }) => `${threadId}:${kind}`).join(" ")

/** Notify about the user's sessions; returns the stop. */
export function startPiNotifications(tabs: PiNotificationTabs): () => void {
  let threads = new Map<string, ThreadSummary>()
  let pending: SessionNews[] = []
  let timer: ReturnType<typeof setTimeout> | undefined
  /** The sessions each shown notification tells of that the user has not seen since, by its tag. */
  const unseenByTag = new Map<string, Set<string>>()
  const typing = watchComposerTyping()

  const isInView = (threadId: string) => document.visibilityState === "visible" && tabs.activeThread() === threadId
  const nameOf = (threadId: string) => tabs.titleOf(threadId) ?? (threads.get(threadId)?.title || "Pi")

  const send = (due: SessionNews[]) => {
    const tag = tagOf(due)
    const firstThread = threads.get(due[0].threadId)
    unseenByTag.set(tag, new Set(due.map(({ threadId }) => threadId)))
    const { title, body } = wordNews(due, nameOf)
    void platform.notify(title, {
      body,
      tag,
      onClick: () => { if (firstThread) tabs.open(firstThread) },
      isObsolete: () => !unseenByTag.has(tag),
    })
  }

  const check = () => {
    clearTimeout(timer)
    pending = pending.filter((news) => isStillTrue(news, threads.get(news.threadId)?.status) && !isInView(news.threadId))
    const { due, checkInMs } = planNews(pending, Date.now(), typing.isTyping())
    pending = pending.filter((news) => !due.includes(news))
    if (due.length > 0) send(due)
    if (checkInMs !== null) timer = setTimeout(check, checkInMs)
  }

  // The thread in view stays read: every read may carry a newer `updatedAt`
  const readInView = () => {
    const threadId = tabs.activeThread()
    if (!threadId || document.visibilityState !== "visible") return
    markThreadRead(threadId)
    pending = pending.filter((news) => news.threadId !== threadId)
    for (const [tag, unseen] of unseenByTag) {
      unseen.delete(threadId)
      if (unseen.size > 0) continue
      unseenByTag.delete(tag)
      platform.closeNotification(tag)
    }
  }

  const stopWatching = watchSessionNews({
    onThreads: (listed) => {
      threads = new Map(listed.map((thread) => [thread.threadId, thread]))
      readInView()
    },
    onNews: ({ threadId }, kind) => {
      if (isInView(threadId)) return
      // Only the latest of a session counts
      pending = [...pending.filter((news) => news.threadId !== threadId), { threadId, kind, arrivedAtMs: Date.now() }]
      check()
    },
  })
  document.addEventListener("visibilitychange", readInView)

  return () => {
    stopWatching()
    typing.stop()
    clearTimeout(timer)
    document.removeEventListener("visibilitychange", readInView)
    for (const tag of unseenByTag.keys()) platform.closeNotification(tag)
  }
}
