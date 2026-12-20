// React bindings of the usage readouts (`@/lib/client`'s `state/threadUsage.ts`): a thread's token sums, every harness's quotas.
// - Thread usage is re-read whenever the live thread loads (first read, resync, rewind) or a turn ends
import { useEffect, useSyncExternalStore } from "react"
import { cacheHitRateOf, harnessUsageResource, liveThread, threadUsageResource, type HarnessUsage, type ThreadUsage } from "@/lib/client"
import { useResource } from "./useResource"

const NO_HARNESS_USAGE: HarnessUsage[] = []

/** The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted. */
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null } {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const { revision } = useSyncExternalStore(live.store.subscribe, live.store.get, live.store.get)
  const resource = threadUsageResource(threadId)
  const { value, error } = useResource(resource)
  const usage = value ?? null

  // The first revision is covered by the load above
  useEffect(() => { if (revision > 1) resource.invalidate() }, [resource, revision])

  return { usage, cacheHitRate: usage && cacheHitRateOf(usage), error }
}

/** Quota meters per harness that declares usage, empty until read. */
export function useHarnessUsage(): HarnessUsage[] {
  return useResource(harnessUsageResource).value ?? NO_HARNESS_USAGE
}
