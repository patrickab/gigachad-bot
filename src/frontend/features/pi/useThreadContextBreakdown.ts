// The context breakdown of one thread, for the top bar's context popover (contract thread-features-seams).
// - Any harness whose capabilities hold `contextUsage`: read through `fetchThreadContextBreakdown`; every other harness answers null
//   and the top bar shows the context total alone
// - Re-read on every revision of the live thread: its load (first read, resync, removed turn) and every ended turn
// - The last read stays shown while the next one runs; a failed read answers null, so the readout falls back to the total
import { useEffect, useState } from "react"
import { useThreadCapabilities, useThreadSelector } from "@/features/threads/useThread"
import { fetchThreadContextBreakdown, type LiveThreadState } from "@/lib/client"
import type { ContextBreakdown } from "./contextUsage"

const selectRevision = (state: LiveThreadState) => state.revision

/** Hold `threadId` live while mounted and answer its context breakdown; null until read, or for a harness without `contextUsage`. */
export function useThreadContextBreakdown(threadId: string): ContextBreakdown | null {
  const isBreakdownOffered = useThreadCapabilities(threadId).has("contextUsage")
  const revision = useThreadSelector(threadId, selectRevision)
  const [read, setRead] = useState<{ threadId: string; breakdown: ContextBreakdown | null } | null>(null)

  useEffect(() => {
    const isThreadLoaded = revision > 0
    if (!isBreakdownOffered || !isThreadLoaded) return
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
  }, [threadId, isBreakdownOffered, revision])

  return isBreakdownOffered && read?.threadId === threadId ? read.breakdown : null
}
