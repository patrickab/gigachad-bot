// The factory answer parser over the release's samples and the shapes an older or newer factory sent.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import { type FactoryAnswerAction, parseFactoryAnswer } from "../factoryAnswers"
import type { Distribution, InsightsMetrics } from "../factoryInsights"
import { INSIGHTS_SAMPLE_ALL, INSIGHTS_SAMPLE_WAVE } from "./insightsSample"

const LIST = ANSWER_SAMPLES["waves.list"]
const BRAINSTORM = ANSWER_SAMPLES["brainstorm.get"]
const PLAN = ANSWER_SAMPLES["plans.get"]

/** The flat tree before the plan panel: `rows` instead of `now`, `plans` and `history`. */
const FLAT_TREE_LIST = {
  ...LIST,
  tree: { header: { time: 1000, count: { done: 0, total: 1, of: "waves" }, cost: 1.25, active: 1, tasks: 0, costPerTask: null, timePerTask: null }, rows: LIST.tree.now },
}
/** Release c6c443b: the header's per-task numbers flat (`costPerTask`, no `perTask`), the agents table without window and totals. */
const C6C443B_WAVE_KEYS_ADDED_LATER = ["branch", "target", "minors", "notes", "updates", "time", "timeouts"]
const C6C443B_LIST = {
  ...LIST,
  waves: LIST.waves.map((wave) => Object.fromEntries(Object.entries(wave).filter(([key]) => !C6C443B_WAVE_KEYS_ADDED_LATER.includes(key)))),
  tree: {
    now: LIST.tree.now, plans: LIST.tree.plans, history: LIST.tree.history,
    header: { active: 1, cost: 1.25, costPerTask: null, timePerTask: null, allInCostPerTask: null, planTimePerTask: null, averagedPlans: 0 },
  },
  agents: { rows: LIST.agents.rows, foot: [{ type: "coder", count: 1, cost: 0.5, time: 1000 }] },
}

const withUnknownKeys = {
  ...LIST,
  extra: { anything: [1, "two"] },
  waves: LIST.waves.map((wave) => ({ ...wave, futureField: 42 })),
}
const firstRow = LIST.tree.now[0]
const rowsNotArray = { ...LIST, tree: { ...LIST.tree, now: [{ ...firstRow, rows: "none" }, ...LIST.tree.now.slice(1)] } }
type Logs = typeof BRAINSTORM.logs
type LogItem = Logs[keyof Logs]["items"][number]
const withoutFields = (item: LogItem, fields: string[]) => Object.fromEntries(Object.entries(item).filter(([key]) => !fields.includes(key)))
/** The sample brainstorm with the first item of `record`'s log changed by `change`. */
function withFirstItem(record: keyof Logs, change: (item: LogItem) => object) {
  const [firstItem, ...otherItems] = BRAINSTORM.logs[record].items
  return { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, [record]: { ...BRAINSTORM.logs[record], items: [change(firstItem), ...otherItems] } } }
}
const ideaWithoutParked = withFirstItem("idea", (item) => withoutFields(item, ["parked"]))
const ideaParkedNumber = withFirstItem("idea", (item) => ({ ...item, parked: 5 }))
const ideaWithoutId = withFirstItem("idea", (item) => withoutFields(item, ["id"]))
const planWithoutFactoryPlans = withFirstItem("plan", (item) => withoutFields(item, ["factory_plans"]))
const specificationWithoutConstraints = withFirstItem("specification", (item) => withoutFields(item, ["constraints"]))
/** A brainstorm written before most record fields existed: every item only its meta, title and text. */
const OLD_ITEM_KEYS = ["id", "seq", "at", "by", "title", "text"]
const oldBrainstorm = {
  ...BRAINSTORM,
  logs: Object.fromEntries(Object.entries(BRAINSTORM.logs).map(([record, log]) => [
    record,
    { ...log, items: log.items.map((item: LogItem) => Object.fromEntries(Object.entries(item).filter(([key]) => OLD_ITEM_KEYS.includes(key)))) },
  ])),
}

type GraphNodes = typeof BRAINSTORM.graph.nodes
/** The sample brainstorm with every graph node changed by `change`. */
const withGraphNodes = (change: (node: GraphNodes[number]) => object) =>
  ({ ...BRAINSTORM, graph: { ...BRAINSTORM.graph, nodes: BRAINSTORM.graph.nodes.map(change) } })
const TIMED = { time: { started: "2026-01-01T10:00:00.000Z", ended: "2026-01-01T11:00:00.000Z" } }
const RUNNING = { time: { started: "2026-01-01T10:00:00.000Z", ended: null } }
const COMMITTED = { commit: { hash: "abc1234", title: "feat: plan tree" } }
const FOUR_TOKENS = { tokens: { input: 10, output: 5, cacheRead: 300, cacheWrite: 20 } }
const graphWithNewFacts = withGraphNodes((node) => ({ ...node, ...TIMED, ...COMMITTED, ...FOUR_TOKENS }))
const graphWithRunningAgent = withGraphNodes((node) => ({ ...node, ...RUNNING }))
/** The factory installed before contract plan-tree-graph: no time, no commit, tokens input and output only. */
const NEWER_NODE_KEYS = ["time", "commit"]
const graphOfOlderFactory = withGraphNodes((node) => ({
  ...Object.fromEntries(Object.entries(node).filter(([key]) => !NEWER_NODE_KEYS.includes(key))), tokens: { input: 10, output: 5 },
}))
const graphWithTimeUnended = withGraphNodes((node) => ({ ...node, time: { started: "2026-01-01T10:00:00.000Z" } }))
const graphWithCacheReadText = withGraphNodes((node) => ({ ...node, tokens: { ...FOUR_TOKENS.tokens, cacheRead: "300" } }))
const graphWithCommitHashNull = withGraphNodes((node) => ({ ...node, commit: { hash: null, title: "" } }))
const [firstRole, ...otherRoles] = INSIGHTS_SAMPLE_ALL.roles
const insightsCostString = { ...INSIGHTS_SAMPLE_ALL, roles: [{ ...firstRole, cost: "4.2" }, ...otherRoles] }
const insightsExtraKeys = {
  ...INSIGHTS_SAMPLE_WAVE, future: { anything: true }, lanes: INSIGHTS_SAMPLE_WAVE.lanes.map((lane) => ({ ...lane, color: 3 })),
}

const BOX: Distribution = { n: 4, min: 1, q1: 2, median: 3, q3: 4, max: 5, low: 1, high: 5 }
const shareOfChars = (chars: number) => ({ chars, share: chars / 1000 })
/** Scope all: every block filled, the wave-only gate lanes empty. */
const METRICS_ALL: InsightsMetrics = {
  coverage: { waves: 3, recorded: 2 },
  context: [{
    role: "coder", medians: { uncached: 8_000, cacheRead: 180_000, output: 16_000 }, cacheShare: 0.9,
    launch: {
      agents: 5,
      parts: {
        systemPrompt: shareOfChars(400), brief: shareOfChars(300), map: shareOfChars(150), contracts: shareOfChars(100),
        other: shareOfChars(50),
      },
    },
  }],
  runtime: {
    wallMs: 1_000,
    segments: [{ segment: "agentsRunning", ms: 700, share: 0.7 }, { segment: "unaccounted", ms: 300, share: 0.3 }],
    gates: [{ kind: "task", runs: 2, queueMs: 50, runMs: 200, steps: [{ step: "types", ms: 200 }] }],
  },
  gateLanes: [],
  toolInput: [{ role: "coder", inTokens: 900, tools: [{ tool: "read", inTokens: 900, share: 1 }] }],
  overhead: { cost: 1.5, costShare: 0.2, output: 9_000, outputShare: 0.1, firstTaskMs: 60_000, firstTaskDistribution: BOX },
  parallelism: { value: 1.8, distribution: BOX, codersAverage: 1.5, codersPeak: 3 },
  failedCalls: { source: "log", tools: [{ tool: "edit", total: 4, byRole: [{ role: "coder", count: 4 }] }] },
  waiting: [{ role: "coder", waitingMs: 100, wallMs: 1_000, share: 0.1, top: [{ id: "coder:a", name: "a", waitingMs: 100, share: 0.1 }] }],
  errors: {
    total: 1, byKind: [{ kind: "rateLimit", count: 1 }], byProvider: [{ provider: "anthropic", count: 1 }],
    rows: [{
      at: "2026-01-01T10:00:00.000Z", agent: "coder:a", name: "a", role: "coder", model: "opus", provider: "anthropic",
      kind: "rateLimit", message: "429",
    }],
  },
  specifications: [{
    plan: "p1", specification: "specification-1", title: "Metrics", wave: "w1", requirements: 4, textChars: 2_000,
    estimate: "1 day", repoLines: 50_000, map: { unexplored: 1, stale: 1, check: 1, current: 1, coverage: 0.25 },
    cost: 3, durationMs: 3_600_000, rounds: 2, tasks: 3,
  }],
}
/** Scope wave of an unrecorded wave: every nullable figure null, a running gate lane. */
const METRICS_WAVE_NULLS: InsightsMetrics = {
  coverage: { waves: 1, recorded: 0 },
  context: [{ role: "coder", medians: null, cacheShare: null, launch: null }],
  runtime: null,
  gateLanes: [{ kind: "plan", task: null, queued: null, started: "2026-01-01T10:00:00.000Z", ended: null, passed: null, steps: [] }],
  toolInput: [],
  overhead: { cost: null, costShare: null, output: null, outputShare: null, firstTaskMs: null, firstTaskDistribution: null },
  parallelism: { value: null, distribution: null, codersAverage: null, codersPeak: null },
  failedCalls: { source: "tables", tools: [] },
  waiting: [{ role: "coder", waitingMs: null, wallMs: null, share: null, top: [] }],
  errors: {
    total: 1, byKind: [], byProvider: [],
    rows: [{ at: "2026-01-01T10:00:00.000Z", agent: null, name: null, role: null, model: "m", provider: "p", kind: "retry", message: "" }],
  },
  specifications: [],
}
const insightsWithoutMetrics = Object.fromEntries(Object.entries(INSIGHTS_SAMPLE_ALL).filter(([key]) => key !== "metrics"))
const metricsShareString = {
  ...INSIGHTS_SAMPLE_WAVE,
  metrics: { ...METRICS_ALL, waiting: [{ ...METRICS_ALL.waiting[0], share: "0.1" }] },
}

type Case = [name: string, action: FactoryAnswerAction, value: unknown, problemPart: string | null]
const CASES: Case[] = [
  ["the waves.list sample", "waves.list", LIST, null],
  ["the brainstorm.get sample", "brainstorm.get", BRAINSTORM, null],
  ["the plans.get sample", "plans.get", PLAN, null],
  ["an answer of version 1", "plans.get", { ...PLAN, version: 1 }, null],
  ["unknown keys at the root and in a row", "waves.list", withUnknownKeys, null],
  ["the flat tree", "waves.list", FLAT_TREE_LIST, "tree.now is missing"],
  ["release c6c443b's list", "waves.list", C6C443B_LIST, "waves[0].branch is missing"],
  ["a newer answer", "plans.get", { ...PLAN, version: 2 }, "the frontend is older than the factory"],
  ["a newer nested brainstorm", "waves.list", { ...LIST, brainstorm: { ...BRAINSTORM, version: 2 } }, "brainstorm answer version 2"],
  ["a fractional version", "brainstorm.get", { ...BRAINSTORM, version: 1.5 }, "version 1.5 is not a positive integer"],
  ["a string version", "brainstorm.get", { ...BRAINSTORM, version: "1" }, "is not a positive integer"],
  ["null", "waves.list", null, "(answer)"],
  ["a string", "plans.get", "waves", "(answer)"],
  ["an array", "brainstorm.get", [BRAINSTORM], "(answer)"],
  ["a row's rows not an array", "waves.list", rowsNotArray, "tree.now[0].rows"],
  ["an idea without parked", "brainstorm.get", ideaWithoutParked, null],
  ["a nested brainstorm's idea without parked", "waves.list", { ...LIST, brainstorm: ideaWithoutParked }, null],
  ["a plan without factory_plans", "brainstorm.get", planWithoutFactoryPlans, null],
  ["a specification without constraints", "brainstorm.get", specificationWithoutConstraints, null],
  ["items of only meta, title and text", "brainstorm.get", oldBrainstorm, null],
  ["an idea's parked a number", "waves.list", { ...LIST, brainstorm: ideaParkedNumber }, "brainstorm.logs.idea.items[0].parked is number"],
  ["an idea without id", "brainstorm.get", ideaWithoutId, "logs.idea.items[0].id is missing"],
  ["graph nodes with time, commit and four token kinds", "brainstorm.get", graphWithNewFacts, null],
  ["a running agent's time", "waves.list", { ...LIST, brainstorm: graphWithRunningAgent }, null],
  ["an older factory's graph", "brainstorm.get", graphOfOlderFactory, null],
  ["a time without ended", "brainstorm.get", graphWithTimeUnended, "graph.nodes[0].time.ended is missing"],
  ["a cache kind as text", "brainstorm.get", graphWithCacheReadText, "graph.nodes[0].tokens.cacheRead is string"],
  ["a commit hash null", "brainstorm.get", graphWithCommitHashNull, "graph.nodes[0].commit.hash is null"],
  ["the insights sample of scope all", "insights", INSIGHTS_SAMPLE_ALL, null],
  ["the insights sample of scope wave", "insights", INSIGHTS_SAMPLE_WAVE, null],
  ["insights with unknown keys", "insights", insightsExtraKeys, null],
  ["a newer insights answer", "insights", { ...INSIGHTS_SAMPLE_ALL, version: 2 }, "the frontend is older than the factory"],
  ["an insights role's cost a string", "insights", insightsCostString, "roles[0].cost is string"],
  ["insights of scope all with metrics", "insights", { ...INSIGHTS_SAMPLE_ALL, metrics: METRICS_ALL }, null],
  ["insights of scope wave with null metrics", "insights", { ...INSIGHTS_SAMPLE_WAVE, metrics: METRICS_WAVE_NULLS }, null],
  ["insights without metrics", "insights", insightsWithoutMetrics, null],
  ["a metrics share a string", "insights", metricsShareString, "metrics.waiting[0].share is string"],
]

describe("parseFactoryAnswer", () => {
  it.each(CASES)("%s", (_name, action, value, problemPart) => {
    const parsed = parseFactoryAnswer(action, value)
    if (problemPart === null) {
      expect(parsed).toEqual({ ok: true, answer: value })
      return
    }
    expect(parsed.ok).toBe(false)
    if (!parsed.ok) expect(parsed.problem).toContain(problemPart)
  })
})
