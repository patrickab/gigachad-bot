// A thread's token and cost sums for the desktop's usage readout.
import { useEffect } from "react"
import { cacheHitRateOf, liveThread, threadUsageResource, type ThreadUsage } from "@/lib/client"
import { useResourceOnMount } from "@/hooks/useResource"

/** The thread's sums, kept current while mounted; null until read, `error` when the read failed. */
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null } {
  const live = liveThread(threadId)
  useEffect(() => live.attach(), [live])
  const { value, error } = useResourceOnMount(threadUsageResource(threadId))
  const usage = value ?? null

  return { usage, cacheHitRate: usage && cacheHitRateOf(usage), error }
}
