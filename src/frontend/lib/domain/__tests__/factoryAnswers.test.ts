// The factory answer parser over the release's samples and the shapes an older or newer factory sent.
// @vitest-environment node
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import { type FactoryAnswerAction, parseFactoryAnswer } from "../factoryAnswers"
import { CAPTURED_INSIGHTS_ALL, CAPTURED_INSIGHTS_WAVE } from "./insightsCaptured"
import { CAPTURED_MAP_AGENT_VIEW } from "./mapAgentViewCaptured"
import { CAPTURED_RELEASE_STATUS } from "./releaseStatusCaptured"
import { CAPTURED_TASKS_LIST } from "./tasksListCaptured"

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
const TIMED = { span: { start: "2026-01-01T10:00:00.000Z", end: "2026-01-01T11:00:00.000Z" } }
const RUNNING = { span: { start: "2026-01-01T10:00:00.000Z", end: null } }
const COMMITTED = { commit: { hash: "abc1234", title: "feat: plan tree" } }
const FOUR_TOKENS = { tokens: { input: 10, output: 5, cacheRead: 300, cacheWrite: 20 } }
const graphWithNewFacts = withGraphNodes((node) => ({ ...node, ...TIMED, ...COMMITTED, ...FOUR_TOKENS }))
const graphWithRunningAgent = withGraphNodes((node) => ({ ...node, ...RUNNING }))
/** The factory installed before contract plan-tree-graph: no span, no commit, tokens input and output only. */
const NEWER_NODE_KEYS = ["span", "commit"]
const graphOfOlderFactory = withGraphNodes((node) => ({
  ...Object.fromEntries(Object.entries(node).filter(([key]) => !NEWER_NODE_KEYS.includes(key))), tokens: { input: 10, output: 5 },
}))
const graphWithSpanUnended = withGraphNodes((node) => ({ ...node, span: { start: "2026-01-01T10:00:00.000Z" } }))
const graphWithSpanNull = withGraphNodes((node) => ({ ...node, span: null }))
const graphWithCacheReadText = withGraphNodes((node) => ({ ...node, tokens: { ...FOUR_TOKENS.tokens, cacheRead: "300" } }))
const graphWithCommitHashNull = withGraphNodes((node) => ({ ...node, commit: { hash: null, title: "" } }))
const WORK_PLAN = {
  kind: "plan", id: "plan-2", title: "graph", state: "waiting", why: "Waits for links", progress: null, parent: null,
  after: [{ id: "plan-1", reason: "needs its links", fulfilled: false }], actions: ["withdraw", "edit_links"],
}
const WORK_WAVE = {
  kind: "wave", id: "wave-1", title: "links: Store them", state: "running", why: null, progress: { done: 1, total: 3 },
  parent: "plan-1", after: [], actions: [],
}
const withWork = (...nodes: object[]) =>
  ({ ...withFirstItem("plan", (item) => ({ ...item, after: ["plan-1: needs its links"] })), work: { nodes } })
const brainstormWithoutWork = Object.fromEntries(Object.entries(BRAINSTORM).filter(([key]) => key !== "work"))
const workOfNewerFactory = withWork({ ...WORK_PLAN, state: "paused", actions: ["resume"] })
const workWithFulfilledText = withWork({ ...WORK_PLAN, after: [{ ...WORK_PLAN.after[0], fulfilled: "no" }] })
const INSIGHTS = ANSWER_SAMPLES.insights
const insightsCostString = { ...INSIGHTS, roles: { ...INSIGHTS.roles, coder: { ...INSIGHTS.roles.coder, cost: "4.2" } } }
const insightsExtraKeys = { ...INSIGHTS, future: { anything: true }, tasks: INSIGHTS.tasks.map((task) => ({ ...task, color: 3 })) }
const insightsShareString = {
  ...INSIGHTS, waiting: { ...INSIGHTS.waiting, coder: { ...INSIGHTS.waiting.coder, share: "0.1" } },
}
const FAILED_PROMOTION = {
  repo: "/home/noob/git/gigachad-bot", from: CAPTURED_RELEASE_STATUS.current, to: CAPTURED_RELEASE_STATUS.master, state: "failed",
  startedAt: "2026-12-15T21:00:00.000Z", endedAt: null, log: "/factory/promotions/last.log", error: "its runner stopped before it ended",
}
const releaseWithPromotion = { ...CAPTURED_RELEASE_STATUS, lastPromotion: FAILED_PROMOTION }
const releaseWithoutLog = { ...CAPTURED_RELEASE_STATUS, lastPromotion: { ...FAILED_PROMOTION, log: undefined } }
/** The stand-in shape the Analytics tab was first built against. */
const insightsOfStandIn = { version: 1, scope: { kind: "all", waves: 1 }, at: INSIGHTS.at, totals: {}, perTask: {}, roles: [] }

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
  ["graph nodes with span, commit and four token kinds", "brainstorm.get", graphWithNewFacts, null],
  ["a running agent's span", "waves.list", { ...LIST, brainstorm: graphWithRunningAgent }, null],
  ["a span null", "brainstorm.get", graphWithSpanNull, null],
  ["an older factory's graph", "brainstorm.get", graphOfOlderFactory, null],
  ["a span without end", "brainstorm.get", graphWithSpanUnended, "graph.nodes[0].span.end is missing"],
  ["a cache kind as text", "brainstorm.get", graphWithCacheReadText, "graph.nodes[0].tokens.cacheRead is string"],
  ["a commit hash null", "brainstorm.get", graphWithCommitHashNull, "graph.nodes[0].commit.hash is null"],
  ["a brainstorm with work", "brainstorm.get", withWork(WORK_PLAN, WORK_WAVE), null],
  ["a nested brainstorm with work", "waves.list", { ...LIST, brainstorm: withWork(WORK_PLAN, WORK_WAVE) }, null],
  ["a brainstorm without work", "brainstorm.get", brainstormWithoutWork, null],
  ["a work state and action this frontend does not know", "brainstorm.get", workOfNewerFactory, null],
  ["a work link's fulfilled as text", "brainstorm.get", workWithFulfilledText, "work.nodes[0].after[0].fulfilled is string"],
  ["the insights sample", "insights", INSIGHTS, null],
  ["the captured insights of all waves", "insights", CAPTURED_INSIGHTS_ALL, null],
  ["the captured insights of one wave", "insights", CAPTURED_INSIGHTS_WAVE, null],
  ["insights with unknown keys", "insights", insightsExtraKeys, null],
  ["a newer insights answer", "insights", { ...INSIGHTS, version: 2 }, "the frontend is older than the factory"],
  ["an insights role's cost a string", "insights", insightsCostString, "roles.coder.cost is string"],
  ["a waiting share a string", "insights", insightsShareString, "waiting.coder.share is string"],
  ["the stand-in shape", "insights", insightsOfStandIn, "insights: waves is missing"],
  ["the captured release status", "release.status", CAPTURED_RELEASE_STATUS, null],
  ["a release status with its last promotion", "release.status", releaseWithPromotion, null],
  ["a promotion without its log", "release.status", releaseWithoutLog, "lastPromotion.log is missing"],
  ["the captured tasks.list", "tasks.list", CAPTURED_TASKS_LIST, null],
  ["a task's state a number", "tasks.list", { tasks: [{ ...CAPTURED_TASKS_LIST.tasks[0], state: 3 }] }, "tasks[0].state is number"],
  ["a task without its coder handle", "tasks.list", { tasks: [{ ...CAPTURED_TASKS_LIST.tasks[0], contextHandles: {} }] }, "tasks[0].contextHandles.coder is missing"],
  ["tasks not an array", "tasks.list", { tasks: "none" }, "tasks is string"],
  ["behind as text", "release.status", { ...CAPTURED_RELEASE_STATUS, behind: "yes" }, "behind is string"],
  ["the captured map.agentView", "map.agentView", CAPTURED_MAP_AGENT_VIEW, null],
  ["an unreadable map with its note", "map.agentView", { ...CAPTURED_MAP_AGENT_VIEW, parts: [], note: "No map" }, null],
  ["a part without its text", "map.agentView", { ...CAPTURED_MAP_AGENT_VIEW, parts: [{ ...CAPTURED_MAP_AGENT_VIEW.parts[0], text: undefined }] }, "parts[0].text is missing"],
  ["tokens as text", "map.agentView", { ...CAPTURED_MAP_AGENT_VIEW, totalTokens: "298k" }, "totalTokens is string"],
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
