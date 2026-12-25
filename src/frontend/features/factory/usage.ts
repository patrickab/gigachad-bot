// Token and dollar lines of a factory task or wave, shared by the timeline, the board's cards and its wave containers.
// Single figures are formatted by `@/lib/domain/factory`.

import { formatCost, formatTokens } from "@/lib/domain/factory"

export function formatUsage(usage: { input: number; output: number }): string {
  return `${formatTokens(usage.input)} in / ${formatTokens(usage.output)} out`
}

/** Flow and spend of a wave header: `↑55k ↓12k · $3.50`, in = input plus cache reads, out = output. */
export function formatFlow(usage: { input: number; output: number; cost: number; cacheRead?: number }): string {
  return `↑${formatTokens(usage.input + (usage.cacheRead ?? 0))} ↓${formatTokens(usage.output)} · ${formatCost(usage.cost)}`
}
