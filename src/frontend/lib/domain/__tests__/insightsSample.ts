// The shared `insights` answers every test of the Analytics tab reads (contract insights-ui): one of scope all, one of scope wave.
import type { Distribution, InsightsAnswer, InsightsRole } from "../factoryInsights"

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
}
