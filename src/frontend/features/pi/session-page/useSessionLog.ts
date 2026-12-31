// The reports and decisions of a session, kept current.
"use client"

import { useEffect, useRef, useState } from "react"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { usePageVisible } from "@/hooks/usePolling"
import { fetchSessionLog, readOnThreadChanges, type PacedRuns } from "@/lib/client"
import type { SessionLog } from "@/lib/domain/threads"
import { errorMessage } from "@/lib/utils"

const REST_MS = 3_000

interface HeldLog {
  threadId: string
  value?: SessionLog
  error: string | null
}

/**
 * Read when the thread changes while `isActive`, and at once when a message settled a decision. A failed read keeps the value.
 * No log is shown for a thread that lists hide, whose changes the backend does not announce.
 */
export function useSessionLog(threadId: string, isActive: boolean): Omit<HeldLog, "threadId"> {
  const openCount = useBriefings(isActive)?.[threadId]?.openDecisions ?? 0
  const isInSight = usePageVisible() && isActive
  const [held, setHeld] = useState<HeldLog>({ threadId, error: null })
  const reads = useRef<PacedRuns | null>(null)

  // Before the effect that starts the reads, whose first read would otherwise be asked for twice
  useEffect(() => { void reads.current?.askAtOnce() }, [openCount])
  useEffect(() => {
    if (!isInSight) return
    const controller = new AbortController()
    const { signal } = controller
    const read = async () => {
      try {
        const value = await fetchSessionLog(threadId, signal)
        if (!signal.aborted) setHeld({ threadId, value, error: null })
      } catch (cause) {
        if (signal.aborted) return
        const error = errorMessage(cause, "Could not read the session log")
        setHeld((earlier) => ({ threadId, value: earlier.threadId === threadId ? earlier.value : undefined, error }))
        throw cause
      }
    }
    const started = readOnThreadChanges(read, { restMs: REST_MS, isConcerned: (threadIds) => threadIds.includes(threadId) })
    reads.current = started
    return () => {
      controller.abort()
      started.stop()
      reads.current = null
    }
  }, [threadId, isInSight])

  return held.threadId === threadId ? { value: held.value, error: held.error } : { value: undefined, error: null }
}
