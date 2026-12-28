// Types of the usage dashboard report that `GET /api/threads/usage/report` returns.
// Adapted from ompweb's `lib/usage-types.ts` (https://github.com/ompweb-dev/ompweb, MIT, Copyright (c) 2026 agegr).

export type UsageTimeRange = "today" | "7d" | "30d" | "90d" | "month" | "all"
export type UsageGranularity = "daily" | "monthly"
export type UsageMetricView = "cost" | "tokens"
export type UsageBreakdownView = "model" | "day" | "project"

export interface UsageReport {
  granularity: UsageGranularity
  summary: {
    totalCost: number
    totalTokens: number
    inputTokens: number
    outputTokens: number
    reasoningTokens: number
    cacheReadTokens: number
    cacheWriteTokens: number
    cacheSavings: number
    tokensPerActiveDay: number
    cachePercentage: number
    /** Percent of cost the provider reported, priced from model rates, and left unpriced. */
    costQuality: { providerReported: number; modelPriced: number; unpriced: number }
  }
  providers: { provider: string; name: string; cost: number; tokens: number; share: number }[]
  timeSeries: {
    label: string
    totalCost: number
    totalTokens: number
    byProvider: Record<string, { cost: number; tokens: number }>
  }[]
  modelBreakdown: { model: string; provider: string; cost: number; tokens: number; share: number }[]
  dayBreakdown: { date: string; label: string; cost: number; tokens: number; share: number }[]
  projectBreakdown: { project: string; projectName: string; cost: number; tokens: number; share: number }[]
  /** Adds up to the total: a request kept on several hosts counts for this one. */
  hostBreakdown: { host: string; name: string; isCurrent: boolean; cost: number; tokens: number; share: number }[]
  scanInfo: { transcriptsScanned: number; usageRecordsCount: number; scannedAt: number }
}
