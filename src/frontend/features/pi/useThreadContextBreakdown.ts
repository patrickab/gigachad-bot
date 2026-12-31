// The context breakdown of one thread, read again after every ended turn and reload.
import { useEffect, useState } from "react"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"
import { useThreadCapabilities, useThreadSelector } from "@/features/threads/useThread"
import { fetchThreadContextBreakdown, type LiveThreadState } from "@/lib/client"
import type { ContextBreakdown } from "./contextUsage"

const selectRevision = (state: LiveThreadState) => state.revision

/** Null until read, after a failed read, and for a harness without `contextUsage`; the last read stays while the next runs. */
export function useThreadContextBreakdown(threadId: string): ContextBreakdown | null {
  const isBreakdownOffered = useThreadCapabilities(threadId).has("contextUsage")
  const revision = useThreadSelector(threadId, selectRevision)
  const areReadsDue = useAreReadsDue()
  const [read, setRead] = useState<{ threadId: string; breakdown: ContextBreakdown | null } | null>(null)

  useEffect(() => {
    const isThreadLoaded = revision > 0
    if (!areReadsDue || !isBreakdownOffered || !isThreadLoaded) return
    const controller = new AbortController()
    fetchThreadContextBreakdown(threadId, controller.signal).then(
      (breakdown) => setRead({ threadId, breakdown }),
      (error) => {
        if (controller.signal.aborted) return
        console.warn(`context breakdown of thread ${threadId} could not be read`, error)
        setRead({ threadId, breakdown: null })
      },
    )
    return () => controller.abort()
  }, [threadId, areReadsDue, isBreakdownOffered, revision])

  return isBreakdownOffered && read?.threadId === threadId ? read.breakdown : null
}
