// The shared `insights` answers every test of the Analytics tab reads (contract insights-ui): one of scope all, one of scope wave.
// - Both carry `metrics` (contract factory-insights-metrics); scope all has 2 of 3 waves recorded, so its coverage note shows
// - Metrics name agents other than the outliers' ("parser"), so tests that find an outlier by name stay unambiguous
import type { Distribution, InsightsAnswer, InsightsMetrics, InsightsRole } from "../factoryInsights"

const distribution = (min: number, median: number, max: number): Distribution => ({
  n: 5, min, q1: (min + median) / 2, median, q3: (median + max) / 2, max, low: min, high: (median + max) / 2,
})
const outputTokens = (total: number) => ({ total, reasoning: total / 4, toolArguments: total / 4, text: total / 2 })

const CODER: InsightsRole = {
  role: "coder", agents: 5,
  tokens: { uncached: 40_000, cacheRead: 900_000, cacheWrite: 60_000, output: outputTokens(80_000) },
  cost: 4.2, costByKind: { uncached: 0.6, cacheRead: 1.35, cacheWrite: 0.25, output: 2 },
  wallMs: 3_000_000, medianWallMs: 540_000, turns: 120, failedCalls: 3,
  distributions: { cost: distribution(0.3, 0.8, 1.6), wallMs: distribution(200_000, 540_000, 1_100_000), output: distribution(6_000, 15_000, 30_000) },
}
const REVIEWER: InsightsRole = {
  role: "reviewer", agents: 5,
  tokens: { uncached: 20_000, cacheRead: 300_000, cacheWrite: 30_000, output: outputTokens(20_000) },
  cost: 1.1, costByKind: { uncached: 0.2, cacheRead: 0.4, cacheWrite: 0.1, output: 0.4 },
  wallMs: 900_000, medianWallMs: 170_000, turns: 40, failedCalls: 0,
  distributions: { cost: distribution(0.1, 0.2, 0.4), wallMs: distribution(60_000, 170_000, 400_000), output: distribution(2_000, 4_000, 9_000) },
}
/** Scouts without figures: every total unknown, its cost distribution null. */
const SCOUT: InsightsRole = {
  role: "scout", agents: 2, tokens: null, cost: null, costByKind: null, wallMs: 120_000, medianWallMs: 60_000, turns: 6,
  failedCalls: 1, distributions: { cost: null, wallMs: distribution(40_000, 60_000, 80_000), output: distribution(500, 800, 1_200) },
}

const launchParts = (systemPrompt: number, brief: number, map: number, contracts: number, other: number) => {
  const total = systemPrompt + brief + map + contracts + other
  const part = (chars: number) => ({ chars, share: chars / total })
  return { systemPrompt: part(systemPrompt), brief: part(brief), map: part(map), contracts: part(contracts), other: part(other) }
}

const METRICS_ALL: InsightsMetrics = {
  coverage: { waves: 3, recorded: 2 },
  context: [
    {
      role: "coder", medians: { uncached: 8_000, cacheRead: 180_000, output: 15_000 }, cacheShare: 0.9,
      launch: { agents: 5, parts: launchParts(40_000, 20_000, 30_000, 10_000, 0) },
    },
    { role: "reviewer", medians: { uncached: 4_000, cacheRead: 60_000, output: 4_000 }, cacheShare: 0.86, launch: null },
    { role: "scout", medians: null, cacheShare: null, launch: null },
  ],
  runtime: {
    wallMs: 6_000_000,
    segments: [
      { segment: "beforeFirstTask", ms: 300_000, share: 0.05 },
      { segment: "agentsRunning", ms: 3_600_000, share: 0.6 },
      { segment: "slotWait", ms: 0, share: 0 },
      { segment: "gateQueue", ms: 300_000, share: 0.05 },
      { segment: "gateRun", ms: 900_000, share: 0.15 },
      { segment: "reviewWait", ms: 300_000, share: 0.05 },
      { segment: "answerWait", ms: 0, share: 0 },
      { segment: "landing", ms: 300_000, share: 0.05 },
      { segment: "idle", ms: 300_000, share: 0.05 },
      { segment: "unaccounted", ms: 0, share: 0 },
    ],
    gates: [{ kind: "task", runs: 5, queueMs: 300_000, runMs: 900_000, steps: [{ step: "types", ms: 400_000 }, { step: "frontend", ms: 500_000 }] }],
  },
  gateLanes: [],
  toolInput: [
    { role: "coder", inTokens: 400_000, tools: [{ tool: "read", inTokens: 300_000, share: 0.75 }, { tool: "bash", inTokens: 100_000, share: 0.25 }] },
  ],
  overhead: { cost: 0.4, costShare: 0.075, output: 3_000, outputShare: 0.03, firstTaskMs: 300_000, firstTaskDistribution: distribution(200_000, 300_000, 600_000) },
  parallelism: { value: 1.6, distribution: distribution(1.1, 1.6, 2.4), codersAverage: 1.4, codersPeak: 3 },
  failedCalls: { source: "tables", tools: [{ tool: "edit", total: 3, byRole: [{ role: "coder", count: 2 }, { role: "scout", count: 1 }] }] },
  waiting: [
    { role: "coder", waitingMs: 600_000, wallMs: 3_000_000, share: 0.2, top: [{ id: "coder:c0ffee04", name: "lexer", waitingMs: 300_000, share: 0.4 }] },
    { role: "scout", waitingMs: null, wallMs: null, share: null, top: [] },
  ],
  errors: {
    total: 1,
    byKind: [{ kind: "rateLimit", count: 1 }],
    byProvider: [{ provider: "anthropic", count: 1 }],
    rows: [{
      at: "2025-06-01T10:20:00.000Z", agent: "coder:c0ffee04", name: "lexer", role: "coder", model: "claude", provider: "anthropic",
      kind: "rateLimit", message: "429 too many requests",
    }],
  },
  specifications: [{
    plan: "insights", specification: "specification-27", title: "Analytics tab", wave: "wave0001", requirements: 12, textChars: 9_000,
    estimate: "two days", repoLines: 80_000, map: { unexplored: 10, stale: 5, check: 5, current: 80, coverage: 0.8 },
    cost: 5.3, durationMs: 2_700_000, rounds: 7, tasks: 5,
  }],
}

const METRICS_WAVE: InsightsMetrics = {
  ...METRICS_ALL,
  coverage: { waves: 1, recorded: 1 },
  runtime: { ...METRICS_ALL.runtime!, wallMs: 2_700_000, segments: METRICS_ALL.runtime!.segments.map((segment) => ({ ...segment, ms: segment.share * 2_700_000 })) },
  gateLanes: [{
    kind: "task", task: "coder:c0ffee01", queued: "2025-06-01T10:40:00.000Z", started: "2025-06-01T10:41:00.000Z",
    ended: "2025-06-01T10:45:00.000Z", passed: true, steps: [{ step: "types", ms: 240_000, passed: true }],
  }],
  overhead: { ...METRICS_ALL.overhead, firstTaskDistribution: null },
  parallelism: { ...METRICS_ALL.parallelism, distribution: null },
  specifications: [],
}

export const INSIGHTS_SAMPLE_ALL: InsightsAnswer = {
  version: 1,
  scope: { kind: "all", waves: 3 },
  at: "2025-06-01T12:00:00.000Z",
  totals: {
    cost: 5.3, costByKind: { uncached: 0.8, cacheRead: 1.75, cacheWrite: 0.35, output: 2.4 }, runtimeMs: 7_200_000, cacheShare: 0.89,
  },
  perTask: {
    tasks: 5, durationMs: 900_000, cost: 0.84,
    distributions: { durationMs: distribution(300_000, 800_000, 1_800_000), cost: distribution(0.4, 0.8, 1.5) },
  },
  roles: [CODER, REVIEWER, SCOUT],
  lanes: [],
  outliers: [
    {
      metric: "wallMs", role: "coder", id: "coder:c0ffee01", name: "parser", wave: "wave0001", tag: "insights/spec-27",
      value: 2_400_000, median: 540_000,
    },
    {
      metric: "output", role: "reviewer", id: "reviewer:beef0002", name: "round 2", wave: "wave0002", tag: "insights/spec-26",
      value: 40_000, median: 4_000,
    },
  ],
  trend: [
    { plan: "plan-a", landedAt: "2025-05-01T10:00:00.000Z", costPerTask: 1.2, durationPerTaskMs: 1_200_000, cacheShare: 0.8, roundsPerTask: 1.5 },
    { plan: "plan-b", landedAt: "2025-05-15T10:00:00.000Z", costPerTask: null, durationPerTaskMs: null, cacheShare: 0.85, roundsPerTask: null },
    { plan: "plan-c", landedAt: "2025-05-30T10:00:00.000Z", costPerTask: 0.8, durationPerTaskMs: 800_000, cacheShare: 0.9, roundsPerTask: 1.2 },
  ],
  unknownAgents: 2,
  metrics: METRICS_ALL,
}

export const INSIGHTS_SAMPLE_WAVE: InsightsAnswer = {
  ...INSIGHTS_SAMPLE_ALL,
  scope: { kind: "wave", wave: "wave0001", tag: "insights/spec-27", plan: "insights" },
  totals: { ...INSIGHTS_SAMPLE_ALL.totals, runtimeMs: 2_700_000 },
  lanes: [
    { id: "coder:c0ffee01", role: "coder", name: "parser", started: "2025-06-01T10:00:00.000Z", ended: "2025-06-01T10:40:00.000Z", wallMs: 2_400_000 },
    { id: "scout:5c0u7003", role: "scout", name: "map", started: "2025-06-01T10:05:00.000Z", ended: "2025-06-01T10:07:00.000Z", wallMs: null },
    { id: "reviewer:beef0002", role: "reviewer", name: "round 1", started: "2025-06-01T10:41:00.000Z", ended: null, wallMs: 120_000 },
  ],
  outliers: [INSIGHTS_SAMPLE_ALL.outliers[0]],
  trend: [],
  metrics: METRICS_WAVE,
}
