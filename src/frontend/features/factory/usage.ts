// Token and dollar figures of a factory task or wave, shared by the timeline, the board's cards and its wave containers.
// Dollars go through `formatCost` of `@/lib/domain/factory`, the one cost formatter of the factory views.

import { formatCost } from "@/lib/domain/factory"

/** Token count, compact from a thousand on: 950, 1.2k, 48k, 3.1M. */
export function formatTokens(count: number): string {
  if (count < 1000) return String(count)
  if (count < 1_000_000) return `${(count / 1000).toFixed(count < 10_000 ? 1 : 0)}k`
  return `${(count / 1_000_000).toFixed(1)}M`
}

export function formatUsage(usage: { input: number; output: number }): string {
  return `${formatTokens(usage.input)} in / ${formatTokens(usage.output)} out`
}

/** Flow and spend of a wave header: `↑55k ↓12k · $3.50`, in = input plus cache reads, out = output. */
export function formatFlow(usage: { input: number; output: number; cost: number; cacheRead?: number }): string {
  return `↑${formatTokens(usage.input + (usage.cacheRead ?? 0))} ↓${formatTokens(usage.output)} · ${formatCost(usage.cost)}`
}
