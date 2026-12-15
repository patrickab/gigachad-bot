// The types of the factory's `insights` answer, verbatim from contracts factory-insights and factory-insights-metrics, for the
// Factory sidebar's Analytics tab.
// - `metrics` (factory-insights-metrics) is optional here: an older factory's answer lacks it, and the views then show the
//   existing figures only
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
  /** Absent in an answer of an older factory. */
  metrics?: InsightsMetrics
}

// The `metrics` block, verbatim from contract factory-insights-metrics.

export interface InsightsMetrics {
  /** Waves of the scope, and how many of them carry specification-30's records (runtime, gate, launch, error facts). */
  coverage: { waves: number; recorded: number }
  /** One per role present in the scope, in the order of InsightsAnswer.roles. */
  context: ContextRole[]
  runtime: RuntimeBreakdown | null
  /** Scope `wave` only (empty for `all`): every gate run of the wave, by started, oldest first. */
  gateLanes: GateLane[]
  /** One per role with any tool-result input, in the order of InsightsAnswer.roles. */
  toolInput: ToolInputRole[]
  overhead: Overhead
  parallelism: Parallelism
  failedCalls: FailedCalls
  /** One per role present in the scope, by share descending, null share last. */
  waiting: WaitingRole[]
  errors: ErrorLog
  /** Scope `all` only (empty for `wave`): one per specification of a plan with a kept wave, by plan start, oldest first. */
  specifications: SpecificationOutcome[]
}

/** A role's context cost. Sums are in InsightsAnswer.roles[].tokens (one owner); this adds what is new. */
export interface ContextRole {
  role: AgentType
  /** Per-agent medians over the role's agents with figures; null: none has figures. */
  medians: { uncached: number; cacheRead: number; output: number } | null
  /** cacheRead / (uncached + cacheRead + cacheWrite), summed over the role; null without input. */
  cacheShare: number | null
  /** Launch context, summed over the role's agents with a launch record; null: none has one. */
  launch: {
    agents: number
    /** Characters per part. `share` is chars / the sum of all five parts, and the shares sum to 1. */
    parts: Record<LaunchPart, { chars: number; share: number }>
  } | null
}
export type LaunchPart = "systemPrompt" | "brief" | "map" | "contracts" | "other"

/** The whole wall time, each instant counted in exactly one segment. */
export interface RuntimeBreakdown {
  /** Wave `wave`: its wall time (up to now while it runs). Scope `all`: the sum of the wall times of the recorded waves (not totals.runtimeMs). */
  wallMs: number
  /** In this order. The ms of all ten sum to wallMs. `unaccounted` is the remainder, >= 0. */
  segments: { segment: RuntimeSegment; ms: number; share: number }[]
  /** gateQueue + gateRun split by gate kind, then by step; kinds without runs left out. */
  gates: {
    kind: GateKind
    runs: number
    queueMs: number
    runMs: number
    /** In run order of the gate's steps; ms summed over runs. */
    steps: { step: string; ms: number }[]
  }[]
}
export type RuntimeSegment =
  | "beforeFirstTask" | "agentsRunning" | "slotWait" | "gateQueue" | "gateRun"
  | "reviewWait" | "answerWait" | "landing" | "idle" | "unaccounted"
export type GateKind = "task" | "merge" | "plan" | "landing"

/** One gate run, for its own swimlane next to the agents' lanes. */
export interface GateLane {
  kind: GateKind
  /** The agent handle of the task it gated (`coder:<id>`); null for plan and landing gates. */
  task: string | null
  /** When it entered the queue; null: not recorded. queued <= started <= ended. */
  queued: string | null
  started: string
  /** null while it runs. */
  ended: string | null
  /** null while it runs. */
  passed: boolean | null
  steps: { step: string; ms: number; passed: boolean }[]
}

/** Tool results' share of a role's input. All figures are estimated from characters. */
export interface ToolInputRole {
  role: AgentType
  /** The role's summed tool-result tokens, > 0. */
  inTokens: number
  /** Every tool with inTokens > 0, by inTokens descending. share = tool inTokens / role inTokens; the shares sum to 1. */
  tools: { tool: string; inTokens: number; share: number }[]
}

export interface Overhead {
  /** Orchestrators, architects and scouts against the scope's total. Shares are null when the total is unknown or 0. */
  cost: number | null
  costShare: number | null
  output: number | null
  outputShare: number | null
  /** From a wave's start to its first task launched. Wave `wave`: that wave's. Scope `all`: the median over recorded waves. null: unknown, or no task launched yet. */
  firstTaskMs: number | null
  /** Scope `all` only; null for `wave`, or with no known value. */
  firstTaskDistribution: Distribution | null
}

export interface Parallelism {
  /** The sum of agent wall times / the wave's wall time. Wave `wave`: that wave's. Scope `all`: the median over waves. null: unknown. */
  value: number | null
  /** Scope `all` only (box plot); null for `wave`, or with no known value. */
  distribution: Distribution | null
  /** Coders running: the wave's time-weighted average and its peak. Scope `all`: the average weighted by wave wall time, and the highest peak. */
  codersAverage: number | null
  codersPeak: number | null
}

export interface FailedCalls {
  /** Where the counts come from: the kept agent tables, or <store>/run/tool-failures.jsonl when that covers the scope better. */
  source: "tables" | "log"
  /** Every tool with failures, by total descending (the five with the most come first). byRole by count descending, roles with 0 left out. */
  tools: { tool: string; total: number; byRole: { role: AgentType; count: number }[] }[]
}

export interface WaitingRole {
  role: AgentType
  /** Summed over the role's agents with both figures known; share = waitingMs / wallMs, null when unknown. */
  waitingMs: number | null
  wallMs: number | null
  share: number | null
  /** Up to 3 agents of the role with the highest share, highest first. */
  top: { id: string; name: string; waitingMs: number; share: number }[]
}

export interface ErrorLog {
  /** Events in scope. 0 with coverage.recorded 0 means not recorded: the consumer shows "not recorded" then. */
  total: number
  /** By count descending. */
  byKind: { kind: ErrorKind; count: number }[]
  byProvider: { provider: string; count: number }[]
  /** The newest events, newest first, at most 200. total says how many there are. */
  rows: {
    at: string
    /** `<type>:<id>` handle, opens its agent window; null when the event names no agent. */
    agent: string | null
    /** As WaveTableRow.name; null with agent null. */
    name: string | null
    role: AgentType | null
    model: string
    provider: string
    kind: ErrorKind
    message: string
  }[]
}
export type ErrorKind = "providerError" | "rateLimit" | "overload" | "retry" | "stopReason" | "slowResponse"

/** A specification's inputs at plan start next to its outcome. Inputs are null when not recorded; outcomes are null when unknown or not done. */
export interface SpecificationOutcome {
  plan: string
  /** `specification-<n>`. */
  specification: string
  title: string
  wave: string | null
  requirements: number | null
  textChars: number | null
  /** The supervisor's estimate, verbatim; null: none given. */
  estimate: string | null
  /** Source lines of the repository at plan start. */
  repoLines: number | null
  /** Files per map state at plan start; coverage = current / all four. */
  map: { unexplored: number; stale: number; check: number; current: number; coverage: number } | null
  cost: number | null
  durationMs: number | null
  rounds: number | null
  tasks: number | null
}
