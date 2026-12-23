// React binding of a thread's usage readout (`@/lib/client`'s `state/threadUsage.ts`): its token and cost sums.
// - Thread usage is re-read whenever the live thread loads (first read, resync, rewind) or a turn ends
import { useEffect, useSyncExternalStore } from "react"
import { cacheHitRateOf, liveThread, threadUsageResource, type ThreadUsage } from "@/lib/client"
import { useResourceOnMount } from "@/hooks/useResource"

/** The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted. */
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null } {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const { revision } = useSyncExternalStore(live.store.subscribe, live.store.get, live.store.get)
  const resource = threadUsageResource(threadId)
  const { value, error } = useResourceOnMount(resource)
  const usage = value ?? null

  // The first revision is covered by the load above
  useEffect(() => { if (revision > 1) resource.invalidate() }, [resource, revision])

  return { usage, cacheHitRate: usage && cacheHitRateOf(usage), error }
}
