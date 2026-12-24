// React binding of a thread's usage readout (`@/lib/client`'s `state/threadUsage.ts`): its token and cost sums.
// - Reads the sums on mount; holding the thread live keeps them current (`state/liveThread.ts`), without a render per event
import { useEffect } from "react"
import { cacheHitRateOf, liveThread, threadUsageResource, type ThreadUsage } from "@/lib/client"
import { useResourceOnMount } from "@/hooks/useResource"

/** The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted. */
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null } {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const { value, error } = useResourceOnMount(threadUsageResource(threadId))
  const usage = value ?? null

  return { usage, cacheHitRate: usage && cacheHitRateOf(usage), error }
}
