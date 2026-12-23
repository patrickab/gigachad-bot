// Usage readout (contract thread-view "Usage") as a shared resource: a thread's token sums.
// - One resource per thread; its React binding re-reads it whenever the live thread loads or a turn ends
import { fetchThreadUsage } from "../api"
import { resourceFamily, type Resource } from "./resource"
import type { ThreadUsage } from "./threadTypes"

const threadUsages = resourceFamily<ThreadUsage>((threadId, signal) => fetchThreadUsage(threadId, signal))

export function threadUsageResource(threadId: string): Resource<ThreadUsage> {
  return threadUsages(threadId)
}

/** Share of the prompt tokens served from cache, null while there are none. */
export function cacheHitRateOf(usage: ThreadUsage): number | null {
  const promptTokens = usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens
  return promptTokens === 0 ? null : usage.cacheReadTokens / promptTokens
}
