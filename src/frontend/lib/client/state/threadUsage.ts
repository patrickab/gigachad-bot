// Each thread's token sums as a shared value, to which every completed turn is added once as it ends.
import { fetchThreadUsage } from "../api"
import { resourceFamily, type Resource } from "./resource"
import type { TurnResult } from "@/lib/domain/threads"
import type { ThreadUsage } from "./threadTypes"

/** Threads whose latest usage read is still running, failed or was aborted. */
const unansweredThreadIds = new Set<string>()
/** Threads that reconnected and counted no turn since. */
const reconnectedThreadIds = new Set<string>()

const threadUsages = resourceFamily<ThreadUsage>(async (threadId, signal) => {
  unansweredThreadIds.add(threadId)
  const usage = await fetchThreadUsage(threadId, signal)
  unansweredThreadIds.delete(threadId)
  return usage
})

export function threadUsageResource(threadId: string): Resource<ThreadUsage> {
  return threadUsages(threadId)
}

function sumOf(usage: ThreadUsage, added: ThreadUsage): ThreadUsage {
  const isCostReported = usage.costUsd !== null || added.costUsd !== null
  return {
    inputTokens: usage.inputTokens + added.inputTokens,
    outputTokens: usage.outputTokens + added.outputTokens,
    cacheReadTokens: usage.cacheReadTokens + added.cacheReadTokens,
    cacheWriteTokens: usage.cacheWriteTokens + added.cacheWriteTokens,
    costUsd: isCostReported ? (usage.costUsd ?? 0) + (added.costUsd ?? 0) : null,
  }
}

/** The thread's events resume after a gap: its next ended turn may be one the sums already hold. */
export function markUsageReconnected(threadId: string): void {
  reconnectedThreadIds.add(threadId)
}

/** Count a turn that just ended in the thread's sums; without sums read yet nothing is made up. */
export function countEndedTurn(threadId: string, result: TurnResult): void {
  if (result.status !== "completed" || !result.usage) return
  const resource = threadUsageResource(threadId)
  const usage = resource.get()
  // Such a turn may be in the sums already, so they are read again instead: the first after a reconnect may be a replayed
  // one, and nobody knows whether an unanswered read counted it
  const isMaybeReplayed = reconnectedThreadIds.delete(threadId)
  const isMaybeCounted = isMaybeReplayed || unansweredThreadIds.has(threadId)
  if (!usage || isMaybeCounted) return resource.invalidate()
  resource.set(sumOf(usage, result.usage))
}

/** Share of the prompt tokens served from cache, null while there are none. */
export function cacheHitRateOf(usage: ThreadUsage): number | null {
  const promptTokens = usage.inputTokens + usage.cacheReadTokens + usage.cacheWriteTokens
  return promptTokens === 0 ? null : usage.cacheReadTokens / promptTokens
}
