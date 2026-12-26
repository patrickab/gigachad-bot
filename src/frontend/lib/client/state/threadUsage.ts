// Usage readout (contract thread-view "Usage") as a shared resource: a thread's token sums.
// - One resource per thread; `liveThread.ts` keeps it current: it adds each ended turn's usage once, however many readouts
//   show it, and has the sums read again when the set of turns may differ
// - The sums equal the backend's (`thread_usage` in `src/lib/threads/engine.py`): only a completed turn with a usage counts
// - A turn is added only to sums whose latest read answered; while a read runs or after one failed, the sums are read again,
//   as nobody knows whether that answer holds the turn. The same goes for the first turn after a reconnect: it may be
//   replayed, and a read made while the socket was down holds it already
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
