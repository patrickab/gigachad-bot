// A factory agent's session as a read-only transcript. Consumes `GET /api/threads/legacy/<id>/items` (`fetchLegacySessionItems`,
// contract legacy-session-transcript: the persisted Pi session file as ThreadItems), provides `useTaskSession` (the transcript,
// read again whenever the task moves, while its owner needs it) for `TaskSession`.
import { useEffect, useMemo, useState } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePolling } from "@/hooks/usePolling"
import { fetchLegacySessionItems, type LegacySessionItems } from "@/lib/client"
import type { Transcript } from "@/features/pi/ThreadTranscript"
import { errorMessage } from "@/lib/utils"
import { TIMELINE_POLL_MS } from "./useTaskTimeline"

/** What a read saw, to tell whether the next one shows anything new. */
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

/**
 * Reads of session `sessionId`, one at a time: a read asked for while one is pending is dropped, and so is every read of an empty id.
 *
 * A read of the same items shows nothing: the session file is append-only and item ids are stable per entry, so the item count and
 * the last item's id say whether an item was added or the branch moved. A tool result fills its existing call item instead of adding
 * one, so the count of answered tool calls is compared too, and `complete` for a partial last line.
 */
function sessionReader(sessionId: string, show: (transcript: Transcript) => void, report: (error: string) => void): () => void {
  let reading = false
  let shown: ReadMark | null = null
  return () => {
    if (sessionId === "" || reading) return
    reading = true
    fetchLegacySessionItems(sessionId)
      .then((read) => {
        const seen = readMarkOf(read)
        if (!isSameRead(shown, seen)) show({ items: read.items, streaming: null, status: "idle", dialog: null })
        shown = seen
        report("")
      })
      .catch((cause) => report(errorMessage(cause, "Could not load the session")))
      .finally(() => { reading = false })
  }
}

/**
 * The transcript of the session `sessionId`, null until the first read.
 *
 * - Read only while `isNeeded`: at once when it becomes needed, the transcript read last stays held meanwhile
 * - Read again whenever `revision` changes, so the read when a task stops still lands, and every `TIMELINE_POLL_MS` while `running`
 * - Nothing is read while the owner does not show it (`isShown`), and once when it is shown again
 * - The poll pauses while the page is hidden or the app tab is not in front, and reads once when either returns
 * - `sessionId` is empty until the task is known, then read at once; once known it is fixed per mount: key the owner by task
 * - A failed read keeps the transcript and sets `error`, the next successful one clears it
 */
<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
export function useTaskSession(sessionId: string, revision: string, running: boolean, isNeeded = true): { transcript: Transcript | null; error: string } {
=======
export function useTaskSession(sessionId: string, revision: string, running: boolean, isShown = true): { transcript: Transcript | null; error: string } {
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995
  const [transcript, setTranscript] = useState<Transcript | null>(null)
  const [error, setError] = useState("")
  const read = useMemo(() => sessionReader(sessionId, setTranscript, setError), [sessionId])
  const isTabActive = useTabActive()

<<<<<<< e179ade430d622544e4d54d78ef357be50a882e1
  useEffect(() => { if (isNeeded) read() }, [read, revision, isNeeded])
  usePolling(read, { intervalMs: TIMELINE_POLL_MS, active: isNeeded && running && isTabActive })
=======
  useEffect(() => { if (isShown) read() }, [read, revision, isShown])
  usePolling(read, { intervalMs: TIMELINE_POLL_MS, active: running && isTabActive && isShown })
>>>>>>> 19d981bcb4e370e7e5a33be0ed2643cee8591995

  return { transcript, error }
}
