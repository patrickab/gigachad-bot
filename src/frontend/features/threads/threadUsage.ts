// Usage readouts (contract thread-view "Usage"): a thread's token sums and every harness's quota meters.
// - Thread usage is a shared resource per thread, re-read whenever the live thread loads (first read, resync, rewind) or a turn ends
// - Harness usage is one value per page, like the harness catalog in `threadLists.ts`
import { useEffect, useSyncExternalStore } from "react"
import { fetchHarnessUsage, fetchThreadUsage } from "@/lib/backend/api"
import { createResource, resourceFamily } from "@/lib/resource"
import { liveThread } from "./liveThread"
import type { HarnessUsage, ThreadUsage } from "./types"

const NO_HARNESS_USAGE: HarnessUsage[] = []

const threadUsages = resourceFamily<ThreadUsage>((threadId, signal) => fetchThreadUsage(threadId, signal))
const harnessUsages = createResource<HarnessUsage[]>(fetchHarnessUsage)

/** Share of the prompt tokens served from cache, null while there are none. */
function cacheHitRateOf(usage: ThreadUsage): number | null {
  const promptTokens = usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens
  return promptTokens === 0 ? null : usage.cacheReadTokens / promptTokens
}

/** The thread's token and cost sums, null until read; holds the thread live while mounted. */
export function useThreadUsage(threadId: string): { usage: ThreadUsage | null; cacheHitRate: number | null } {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const { revision } = useSyncExternalStore(live.store.subscribe, live.store.get, live.store.get)
  const resource = threadUsages(threadId)
  const usage = useSyncExternalStore(resource.subscribe, resource.get, resource.get) ?? null

  useEffect(() => {
    const controller = new AbortController()
    resource.load(controller.signal).catch(() => {})
    return () => controller.abort()
  }, [resource])
  // The first revision is covered by the load above
  useEffect(() => { if (revision > 1) resource.invalidate() }, [resource, revision])

  return { usage, cacheHitRate: usage && cacheHitRateOf(usage) }
}

/** Quota meters per harness that declares usage, empty until read. */
export function useHarnessUsage(): HarnessUsage[] {
  const usage = useSyncExternalStore(harnessUsages.subscribe, harnessUsages.get, harnessUsages.get)
  useEffect(() => {
    const controller = new AbortController()
    harnessUsages.load(controller.signal).catch(() => {})
    return () => controller.abort()
  }, [])
  return usage ?? NO_HARNESS_USAGE
}
