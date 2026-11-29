"use client"

import { useEffect, useState } from "react"
import { fetchPiSessionEntries } from "@/lib/backend/api"
import { observePiSocket, type HostEvent } from "./piSocket"
import { transcriptOfEntries, type Transcript } from "./transcript"

/** A `sessions_changed` event that may concern session `sessionId`'s file: it names no path, or that file (`<timestamp>_<id>.jsonl`). */
function concernsSession(event: HostEvent, sessionId: string): boolean {
  if (event.type !== "sessions_changed") return false
  const paths = Array.isArray(event.sessionPaths) ? event.sessionPaths as string[] : []
  return paths.length === 0 || paths.some((path) => path.endsWith(`_${sessionId}.jsonl`))
}

/** The transcript of session `sessionId` as its file holds it, null until the first read, following the file as it grows. */
export function useSessionFile(sessionId: string): { transcript: Transcript | null; error: string } {
  const [file, setFile] = useState<{ sessionId: string; transcript: Transcript | null; error: string }>({ sessionId, transcript: null, error: "" })

  useEffect(() => {
    let active = true
    let reading = false
    // A change reported during a read: read once more after it
    let changedWhileReading = false

    const read = async () => {
      if (reading) {
        changedWhileReading = true
        return
      }
      reading = true
      do {
        changedWhileReading = false
        try {
          const transcript = transcriptOfEntries(await fetchPiSessionEntries(sessionId))
          if (active) setFile({ sessionId, transcript, error: "" })
        } catch (reason) {
          const error = reason instanceof Error ? reason.message : String(reason)
          if (active) setFile((current) => ({ sessionId, transcript: current.sessionId === sessionId ? current.transcript : null, error }))
        }
      } while (active && changedWhileReading)
      reading = false
    }

    void read()
    const unobserve = observePiSocket({
      onHostEvent: (event) => { if (concernsSession(event, sessionId)) void read() },
      onOpen: () => void read(),
    }, { hold: true })
    return () => {
      active = false
      unobserve()
    }
  }, [sessionId])

  if (file.sessionId !== sessionId) return { transcript: null, error: "" }
  return { transcript: file.transcript, error: file.error }
}
