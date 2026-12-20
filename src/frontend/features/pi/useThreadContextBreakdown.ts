// The context-usage breakdown of one thread (contract thread-tab-parts), for the top bar's context popover.
// - Pi threads only: built from Pi's `widget/context_usage` items (`threadContextBreakdown` of `contextUsage.ts`); every other
//   harness answers null and the top bar shows the total from the thread's `contextUsage`, noting it has no tool breakdown
// - Reads the transcript's items through `useThreadSelector`, so a streamed delta does not re-parse the widget
import { useMemo } from "react"
import { useThreadSelector } from "@/features/threads/useThread"
import { PI_HARNESS } from "@/lib/domain/threads"
import { threadContextBreakdown, type ContextBreakdown } from "./contextUsage"

/** Hold `threadId` live while mounted and answer its Pi context breakdown; null before the summary is read or for another harness. */
export function useThreadContextBreakdown(threadId: string): ContextBreakdown | null {
  const harness = useThreadSelector(threadId, (state) => state.summary?.harness ?? null)
  const items = useThreadSelector(threadId, (state) => state.thread.transcript.items)
  const isPiThread = harness === PI_HARNESS
  return useMemo(() => (isPiThread ? threadContextBreakdown(items) : null), [isPiThread, items])
}
