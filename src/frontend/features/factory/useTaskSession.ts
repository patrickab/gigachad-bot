// A factory agent's session as a read-only transcript, kept current while it is shown.
import { useMemo, useState } from "react"
import { RUNNING_FALLBACK_MS, useFactoryNotices } from "@/hooks/useFactoryNotices"
import { fetchLegacySessionItems, type LegacySessionItems } from "@/lib/client"
import type { Transcript } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

/** A session as last read: `transcript` is null until a read worked, `error` is "" unless the last read failed. */
export interface TaskSessionRead {
  transcript: Transcript | null
  error: string
}

const UNREAD: TaskSessionRead = { transcript: null, error: "" }

type SessionItem = LegacySessionItems["items"][number]

/** Whether `item` is a log entry of the factory, which no view draws. */
const isLogEntry = (item: SessionItem): boolean => item.kind === "harness" && item.type.startsWith("entry/")

/** What stands in the place of the transcript, null when there are messages to draw. */
export function sessionPlaceholder({ transcript, error }: TaskSessionRead): string | null {
  if (!transcript) return error || "Loading session"
  // Right for an agent that has only just started as well as for a finished one
  return transcript.items.every(isLogEntry) ? "No messages in this session so far" : null
}

/** What tells one read from the next: a tool result fills its existing call item, a partial last line completes. */
interface ReadMark {
  count: number
  lastItemId: string | undefined
  answeredToolCallCount: number
  isComplete: boolean
}

function readMarkOf({ items, complete }: LegacySessionItems): ReadMark {
  const answeredToolCallCount = items.filter((item) => item.kind === "toolCall" && item.result !== undefined).length
  return { count: items.length, lastItemId: items.at(-1)?.itemId, answeredToolCallCount, isComplete: complete }
}

function isSameRead(shown: ReadMark | null, seen: ReadMark): boolean {
  if (shown === null) return false
  const isSameItems = shown.count === seen.count && shown.lastItemId === seen.lastItemId
  return isSameItems && shown.answeredToolCallCount === seen.answeredToolCallCount && shown.isComplete === seen.isComplete
}

/** Each call reads session `sessionId` on and hands `show` what is known of it, the same object when nothing changed. */
function sessionReader(sessionId: string, show: (session: TaskSessionRead) => void): () => Promise<void> {
  let session = UNREAD
  let shown: ReadMark | null = null
  let held: SessionItem[] = []
  return async () => {
    try {
      const read = await (held.length === 0 ? fetchLegacySessionItems(sessionId) : fetchLegacySessionItems(sessionId, undefined, held))
      held = read.items
      const seen = readMarkOf(read)
      if (!isSameRead(shown, seen)) session = { transcript: { items: read.items, streaming: null, status: "idle", dialog: null }, error: "" }
      else if (session.error !== "") session = { ...session, error: "" }
      shown = seen
    } catch (cause) {
      session = { ...session, error: errorMessage(cause, "Could not load the session") }
    }
    show(session)
  }
}

/**
 * The transcript of the session `sessionId`, empty while that is not known yet.
 *
 * - Read only while `isShown`, the page is visible and the app tab is in front: at once when that begins, then on each news of the session
 * - A new `sessionId` starts without a transcript, a failed read keeps the one held
 */
export function useTaskSession(sessionId: string, running: boolean, isShown = true): TaskSessionRead {
  const [held, setHeld] = useState({ sessionId, session: UNREAD })
  if (held.sessionId !== sessionId) setHeld({ sessionId, session: UNREAD })
  const read = useMemo(() => sessionReader(sessionId, (session) => setHeld((current) => {
    const isFormerSession = current.sessionId !== sessionId
    return isFormerSession || current.session === session ? current : { sessionId, session }
  })), [sessionId])

  useFactoryNotices(read, {
    topics: [`session:${sessionId}`],
    isShown: isShown && sessionId !== "",
    fallbackMs: running ? RUNNING_FALLBACK_MS : null,
  })

  return held.sessionId === sessionId ? held.session : UNREAD
}
