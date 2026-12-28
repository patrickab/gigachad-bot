// Token and dollar lines of a factory task or wave.
import { formatCost, formatTokens } from "@/lib/domain/factory"

export function formatUsage(usage: { input: number; output: number }): string {
  return `${formatTokens(usage.input)} in / ${formatTokens(usage.output)} out`
}

/** `↑55k ↓12k · $3.50`: input with cache reads, output, cost. */
export function formatFlow(usage: { input: number; output: number; cost: number; cacheRead?: number }): string {
  return `↑${formatTokens(usage.input + (usage.cacheRead ?? 0))} ↓${formatTokens(usage.output)} · ${formatCost(usage.cost)}`
}
