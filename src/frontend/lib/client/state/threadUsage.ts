// Usage readouts (contract thread-view "Usage") as shared resources: a thread's token sums and every harness's quota meters.
// - Thread usage is one resource per thread; its React binding re-reads it whenever the live thread loads or a turn ends
// - Harness usage is one value per page, like the harness catalog in `threadLists.ts`
import { fetchHarnessUsage, fetchThreadUsage } from "../api"
import { createResource, resourceFamily, type Resource } from "./resource"
import type { HarnessUsage, ThreadUsage } from "./threadTypes"

const threadUsages = resourceFamily<ThreadUsage>((threadId, signal) => fetchThreadUsage(threadId, signal))

export const harnessUsageResource = createResource<HarnessUsage[]>((signal) => fetchHarnessUsage(signal))

export function threadUsageResource(threadId: string): Resource<ThreadUsage> {
  return threadUsages(threadId)
}

/** Share of the prompt tokens served from cache, null while there are none. */
export function cacheHitRateOf(usage: ThreadUsage): number | null {
  const promptTokens = usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens
  return promptTokens === 0 ? null : usage.cacheReadTokens / promptTokens
}
