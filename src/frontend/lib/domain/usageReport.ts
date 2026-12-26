// Usage dashboard report, the shape `GET /api/threads/usage/report` returns (`src/lib/model_access/usage_report.py`).
// Adapted from ompweb's `lib/usage-types.ts` (https://github.com/ompweb-dev/ompweb, MIT, Copyright (c) 2026 agegr).

export type UsageTimeRange = "today" | "7d" | "30d" | "90d" | "month" | "all"
export type UsageGranularity = "daily" | "monthly"
export type UsageMetricView = "cost" | "tokens"
export type UsageBreakdownView = "model" | "day" | "project"

export interface UsageReport {
  timeRange: UsageTimeRange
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
    activeDays: number
    tokensPerActiveDay: number
    cachePercentage: number
    /** Percent of cost the provider reported, priced from model rates, and left unpriced. */
    costQuality: { providerReported: number; modelPriced: number; unpriced: number }
  }
  providers: { provider: string; name: string; cost: number; tokens: number; share: number }[]
  timeSeries: {
    date: string
    label: string
    timestamp: number
    totalCost: number
    totalTokens: number
    byProvider: Record<string, { cost: number; tokens: number }>
  }[]
  modelBreakdown: {
    model: string
    provider: string
    cost: number
    tokens: number
    inputTokens: number
    outputTokens: number
    cacheReadTokens: number
    cacheWriteTokens: number
    reasoningTokens: number
    share: number
    recordsCount: number
  }[]
  dayBreakdown: { date: string; label: string; cost: number; tokens: number; inputTokens: number; outputTokens: number; cacheReadTokens: number; share: number }[]
  projectBreakdown: { project: string; projectName: string; cost: number; tokens: number; share: number; sessionsCount: number }[]
  /** Adds up to the total: a request kept on several hosts counts for this one. */
  hostBreakdown: { host: string; name: string; isCurrent: boolean; cost: number; tokens: number; share: number }[]
  scanInfo: { transcriptsScanned: number; transcriptsOutsideWindow: number; usageRecordsCount: number; durationSeconds: number; scannedAt: number }
}
