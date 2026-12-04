// A task's coder session as a transcript. Consumes `GET /api/pi/sessions/<id>/entries` (the persisted session file),
// provides `useTaskSession` (the transcript, read again whenever the task moves).
import { useEffect, useState } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePolling } from "@/hooks/usePolling"
import { fetchPiSessionEntries } from "@/lib/backend/api"
import { transcriptOfEntries, type Transcript } from "@/features/pi/transcript"
import { errorMessage } from "@/lib/utils"
import { TIMELINE_POLL_MS } from "./useTaskTimeline"

/**
 * Reads of session `sessionId`, one at a time: a read asked for while one is pending is dropped.
 *
 * A read of the same entries shows nothing: the session file is append-only, so the entry count, the last entry's id
 * and the leaf say whether anything was added or the branch moved.
 */
function sessionReader(sessionId: string, show: (transcript: Transcript) => void, report: (error: string) => void): () => void {
  let reading = false
  let shown: { count: number; lastId: string | undefined; leafId: string | null } | null = null
  return () => {
    if (reading) return
    reading = true
    fetchPiSessionEntries(sessionId)
      .then((entries) => {
        const seen = { count: entries.entries.length, lastId: entries.entries.at(-1)?.id, leafId: entries.leafId }
        const isUnchanged = shown !== null && shown.count === seen.count && shown.lastId === seen.lastId && shown.leafId === seen.leafId
        if (!isUnchanged) show(transcriptOfEntries(entries))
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
 * - Read again whenever `revision` changes, so the read when a task stops still lands, and every `TIMELINE_POLL_MS` while `running`
 * - The poll pauses while the page is hidden or the app tab is not in front, and reads once when either returns
 * - `sessionId` is fixed per mount: key the owner by task
 * - A failed read keeps the transcript and sets `error`, the next successful one clears it
 */
export function useTaskSession(sessionId: string, revision: string, running: boolean): { transcript: Transcript | null; error: string } {
  const [transcript, setTranscript] = useState<Transcript | null>(null)
  const [error, setError] = useState("")
  const [read] = useState(() => sessionReader(sessionId, setTranscript, setError))
  const isTabActive = useTabActive()

  useEffect(() => { read() }, [read, revision])
  usePolling(read, { intervalMs: TIMELINE_POLL_MS, active: running && isTabActive })

  return { transcript, error }
}
