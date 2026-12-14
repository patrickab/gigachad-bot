// The types of the factory's `insights` answer, verbatim from contract factory-insights, for the Factory sidebar's Analytics tab.
// - A stand-in until a factory release with `insights` is synced (`scripts/sync-factory-answers.sh`): then these names come
//   from `agent-factory/answers` and this module goes
// - Checked at runtime by the one answer parser (lib/domain/factoryAnswers.ts); every null means unknown, never 0

import type { AgentType, OutputTokens } from "agent-factory/answers"

/** Five-number summary of known values (unknown ones left out), quartiles by linear interpolation (R type 7). */
export interface Distribution {
  /** Values summarised, >= 1. */
  n: number
  min: number
  q1: number
  median: number
  q3: number
  max: number
  /** Tukey whisker ends: the most extreme values within [q1 - 1.5 IQR, q3 + 1.5 IQR]; min <= low <= q1, q3 <= high <= max. */
  low: number
  high: number
}
/** Dollars by token kind; sums to the cost it splits (rounding aside). */
export type CostByKind = { uncached: number; cacheRead: number; cacheWrite: number; output: number }
/** One role over the scope's agents of that role. */
export interface InsightsRole {
  role: AgentType
  agents: number
  /** Summed over agents with figures; `uncached`, `cacheRead`, `cacheWrite` as in InputTokens. null: no agent of the role has figures. */
  tokens: { uncached: number; cacheRead: number; cacheWrite: number; output: OutputTokens } | null
  /** Dollars, unrounded, summed over known costs; null: none known. */
  cost: number | null
  costByKind: CostByKind | null
  /** ms, summed and median over known wall times; null: none known. */
  wallMs: number | null
  medianWallMs: number | null
  turns: number
  failedCalls: number
  /** Over the role's agents; null: no known value. `output` is output tokens (OutputTokens.total). */
  distributions: { cost: Distribution | null; wallMs: Distribution | null; output: Distribution | null }
}
/** One agent's time within the scope, for swimlanes. */
export interface InsightsLane {
  /** `<type>:<id>` handle, opens its agent window. */
  id: string
  role: AgentType
  /** As `WaveTableRow.name`. */
  name: string
  /** ISO 8601 UTC (`Date.toISOString()`); `ended` null while it runs. started <= ended. */
  started: string
  ended: string | null
  /** Its time at work (`AgentRun.time`); null: unknown. May be less than ended - started. */
  wallMs: number | null
}
export interface InsightsOutlier {
  /** Never cost: tiers differ. */
  metric: "wallMs" | "output"
  role: AgentType
  /** `<type>:<id>` handle. */
  id: string
  name: string
  wave: string
  tag: string
  /** The agent's value and its role's median within the scope (ms or output tokens). value > q3 + 1.5 IQR of the role. */
  value: number
  median: number
}
/** One landed plan. null: unknown (no done task, or an unknown member). */
export interface InsightsTrendPoint {
  plan: string
  /** ISO, when it landed. */
  landedAt: string
  costPerTask: number | null
  durationPerTaskMs: number | null
  cacheShare: number | null
  roundsPerTask: number | null
}
export interface InsightsAnswer {
  version: number
  scope: { kind: "all"; waves: number } | { kind: "wave"; wave: string; tag: string; plan: string }
  /** ISO: when it was computed. */
  at: string
  totals: {
    /** Dollars, unrounded, every agent of the scope once; null: none known. */
    cost: number | null
    costByKind: CostByKind | null
    /** ms of wall clock in which at least one wave of the scope ran (one wave: its span, up to now while it runs). */
    runtimeMs: number
    /** cacheRead over all input (uncached + cacheRead + cacheWrite), 0..1; null without input. */
    cacheShare: number | null
  }
  /** Over the scope's done tasks: a task's duration from its launch to done; its cost its own agents' (coder or documenter, its scouts). */
  perTask: {
    tasks: number
    /** Means; null without a done task. */
    durationMs: number | null
    cost: number | null
    distributions: { durationMs: Distribution | null; cost: Distribution | null }
  }
  /** One per role present in the scope, by cost descending, unknown cost last. */
  roles: InsightsRole[]
  /** Scope `wave` only (empty for `all`): every agent of the wave, by started, oldest first. */
  lanes: InsightsLane[]
  /** By role, then by value / median descending. */
  outliers: InsightsOutlier[]
  /** Scope `all` only (empty for `wave`): landed plans in landing order, oldest first. */
  trend: InsightsTrendPoint[]
  /** Agents of the scope without figures or cost, left out of sums and distributions. */
  unknownAgents: number
}
