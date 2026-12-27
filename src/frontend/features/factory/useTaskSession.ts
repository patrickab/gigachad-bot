// A factory agent's session as a read-only transcript. Consumes `GET /api/threads/legacy/<id>/items` (`fetchLegacySessionItems`,
// contract legacy-session-transcript: the persisted Pi session file as ThreadItems), provides `useTaskSession` (the transcript,
// read again on news of the session, while its owner shows it) for `TaskSession`.
// - `useFactoryNotices` says when to read, and never runs two reads at once
import { useMemo, useState } from "react"
import { RUNNING_FALLBACK_MS, useFactoryNotices } from "@/hooks/useFactoryNotices"
import { fetchLegacySessionItems, type LegacySessionItems } from "@/lib/client"
import type { Transcript } from "@/features/pi/ThreadTranscript"
import { errorMessage } from "@/lib/utils"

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
 * Reads of session `sessionId`, each on from the items the one before held; the caller runs one at a time.
 *
 * A read of the same items shows nothing: the session file is append-only and item ids are stable per entry, so the item count and
 * the last item's id say whether an item was added or the branch moved. A tool result fills its existing call item instead of adding
 * one, so the count of answered tool calls is compared too, and `complete` for a partial last line.
 */
function sessionReader(sessionId: string, show: (transcript: Transcript) => void, report: (error: string) => void): () => Promise<void> {
  let shown: ReadMark | null = null
  let held: LegacySessionItems["items"] = []
  return async () => {
    try {
      const read = await (held.length === 0 ? fetchLegacySessionItems(sessionId) : fetchLegacySessionItems(sessionId, undefined, held))
      held = read.items
      const seen = readMarkOf(read)
      if (!isSameRead(shown, seen)) show({ items: read.items, streaming: null, status: "idle", dialog: null })
      shown = seen
      report("")
    } catch (cause) {
      report(errorMessage(cause, "Could not load the session"))
    }
  }
}

/**
 * The transcript of the session `sessionId`, null until the first read.
 *
 * - Read only while the owner shows it (`isShown`): at once when shown again, the transcript read last stays held meanwhile
 * - Read again on each news of the session, the last of an ended agent too, and on the slow fallback while `running`
 * - Nothing is read while the page is hidden or the app tab is not in front, and once when either returns
 * - `sessionId` is empty until the task is known, then read at once; once known it is fixed per mount: key the owner by task
 * - A failed read keeps the transcript and sets `error`, the next successful one clears it
 */
export function useTaskSession(sessionId: string, running: boolean, isShown = true): { transcript: Transcript | null; error: string } {
  const [transcript, setTranscript] = useState<Transcript | null>(null)
  const [error, setError] = useState("")
  const read = useMemo(() => sessionReader(sessionId, setTranscript, setError), [sessionId])

  useFactoryNotices(read, {
    topics: [`session:${sessionId}`],
    isShown: isShown && sessionId !== "",
    fallbackMs: running ? RUNNING_FALLBACK_MS : null,
  })

  return { transcript, error }
}
