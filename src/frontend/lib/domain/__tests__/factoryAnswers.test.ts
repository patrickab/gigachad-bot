// @vitest-environment node
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { WavesListPart } from "agent-factory/answers"
import { describe, expect, it } from "vitest"
import { type FactoryAnswerAction, parseFactoryAnswer } from "../factoryAnswers"
import { CAPTURED_MAP_AGENT_VIEW } from "./mapAgentViewCaptured"
import { CAPTURED_RELEASE_STATUS } from "./releaseStatusCaptured"
import { taskRow } from "./taskRowSample"

const LIST = ANSWER_SAMPLES["waves.list"]
const BRAINSTORM = ANSWER_SAMPLES["brainstorm.get"]
const PLAN = ANSWER_SAMPLES["plans.get"]

const withUnknownKeys = {
  ...LIST,
  extra: { anything: [1, "two"] },
  waves: LIST.waves.map((wave) => ({ ...wave, futureField: 42 })),
}
const [firstAgent, ...otherAgents] = LIST.agents.rows
const sessionIdsNotArray = { ...LIST, agents: { ...LIST.agents, rows: [{ ...firstAgent, sessionIds: "none" }, ...otherAgents] } }
const UNREADABLE_WAVE = { kind: "wave", id: "wave-1", why: "its log cannot be read" }
type Logs = typeof BRAINSTORM.logs
type LogItem = Logs[keyof Logs]["items"][number]
const withoutFields = (item: LogItem, fields: string[]) => Object.fromEntries(Object.entries(item).filter(([key]) => !fields.includes(key)))
function withFirstItem(record: keyof Logs, change: (item: LogItem) => object) {
  const [firstItem, ...otherItems] = BRAINSTORM.logs[record].items
  return { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, [record]: { ...BRAINSTORM.logs[record], items: [change(firstItem), ...otherItems] } } }
}
const ideaWithoutParked = withFirstItem("idea", (item) => withoutFields(item, ["parked"]))
const ideaParkedNumber = withFirstItem("idea", (item) => ({ ...item, parked: 5 }))
const planParked = withFirstItem("plan", (item) => ({ ...item, parked: "yes" }))
const ideaWithoutId = withFirstItem("idea", (item) => withoutFields(item, ["id"]))
const planWithoutFactoryPlans = withFirstItem("plan", (item) => withoutFields(item, ["factory_plans"]))
const specificationWithoutConstraints = withFirstItem("specification", (item) => withoutFields(item, ["constraints"]))
// As written before most record fields existed
const OLD_ITEM_KEYS = ["id", "seq", "at", "by", "title", "text"]
const oldBrainstorm = {
  ...BRAINSTORM,
  logs: Object.fromEntries(Object.entries(BRAINSTORM.logs).map(([record, log]) => [
    record,
    { ...log, items: log.items.map((item: LogItem) => Object.fromEntries(Object.entries(item).filter(([key]) => OLD_ITEM_KEYS.includes(key)))) },
  ])),
}

type GraphNodes = typeof BRAINSTORM.graph.nodes
const withGraphNodes = (change: (node: GraphNodes[number]) => object) =>
  ({ ...BRAINSTORM, graph: { ...BRAINSTORM.graph, nodes: BRAINSTORM.graph.nodes.map(change) } })
const TIMED = { span: { start: "2026-01-01T10:00:00.000Z", end: "2026-01-01T11:00:00.000Z" } }
const RUNNING = { span: { start: "2026-01-01T10:00:00.000Z", end: null } }
const COMMITTED = { commit: { hash: "abc1234", title: "feat: plan tree" } }
const FOUR_TOKENS = { tokens: { input: 10, output: 5, cacheRead: 300, cacheWrite: 20 } }
const graphWithNewFacts = withGraphNodes((node) => ({ ...node, ...TIMED, ...COMMITTED, ...FOUR_TOKENS }))
const graphWithRunningAgent = withGraphNodes((node) => ({ ...node, ...RUNNING }))
const graphWithoutCacheKinds = withGraphNodes((node) => ({ ...node, tokens: { input: 10, output: 5 } }))
const graphWithSpanNull = withGraphNodes((node) => ({ ...node, span: null }))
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
const INSIGHTS = ANSWER_SAMPLES.insights
const insightsExtraKeys = { ...INSIGHTS, future: { anything: true }, tasks: INSIGHTS.tasks.map((task) => ({ ...task, color: 3 })) }
const FAILED_PROMOTION = {
  repo: "/home/noob/git/gigachad-bot", from: CAPTURED_RELEASE_STATUS.current, to: CAPTURED_RELEASE_STATUS.master, state: "failed",
  startedAt: "2026-12-15T21:00:00.000Z", endedAt: null, log: "/factory/promotions/last.log", error: "its runner stopped before it ended",
}
const releaseWithPromotion = { ...CAPTURED_RELEASE_STATUS, lastPromotion: FAILED_PROMOTION }

const TASKS_LIST = {
  tasks: [taskRow(), taskRow({ state: "done", merged: "abc1234" }), taskRow({ state: null, round: null, reason: null, at: null, usage: null, agents: null })],
}

const SLIM = ANSWER_SAMPLES["brainstorm.get slim"]
const DETAILS = ANSWER_SAMPLES["brainstorm.details"]
const slimWithCostText = { ...SLIM, settledPlans: { "plan-1": { ...SLIM.settledPlans["plan-1"], cost: "1" } } }
const detailsWithPart = (part: object) => ({ ...DETAILS, plans: { "plan-1": { key: "k", part: { ...DETAILS.plans["plan-1"].part, ...part } } } })

const [LISTED_WAVE] = LIST.waves
const WHOLE_WAVE = { ...LISTED_WAVE, tasks: LISTED_WAVE.tasks.map((task) => ({ ...task, request: "" })), taskReviews: [], contracts: [] }
const WAVE_TABLE = {
  wave: "w1", tag: "p/w1", plan: "p", at: "2026-01-01T00:00:00.000Z", rows: [], byRole: {}, estimated: "",
  flow: { coders: null, longestChain: null, idleMs: 0 },
}

type Case = [name: string, action: FactoryAnswerAction, value: unknown, problemPart: string | null]
const CASES: Case[] = [
  ["the waves.list sample", "waves.list", LIST, null],
  ["a waves.list answer naming an unreadable wave", "waves.list", { ...LIST, unknown: [UNREADABLE_WAVE] }, null],
  ["an unknown without its reason", "waves.list", { ...LIST, unknown: [{ ...UNREADABLE_WAVE, why: undefined }] }, "unknown[0].why is missing"],
  ["the brainstorm.get sample", "brainstorm.get", BRAINSTORM, null],
  ["the slim brainstorm.get sample", "brainstorm.get", SLIM, null],
  ["a settled plan's cost as text", "brainstorm.get", slimWithCostText, "settledPlans.plan-1.cost is string"],
  ["the brainstorm.details sample", "brainstorm.details", DETAILS, null],
  ["a plan part without its points", "brainstorm.details", detailsWithPart({ points: undefined }), "plans.plan-1.part.points is missing"],
  ["a plan part's malformed node", "brainstorm.details", detailsWithPart({ graphNodes: [{ kind: "wave" }] }), "plans.plan-1.part.graphNodes[0].id is missing"],
  ["the plans.get sample", "plans.get", PLAN, null],
  ["an answer of version 1", "plans.get", { ...PLAN, version: 1 }, null],
  ["unknown keys at the root and in a row", "waves.list", withUnknownKeys, null],
  ["a newer answer", "plans.get", { ...PLAN, version: 2 }, "the frontend is older than the factory"],
  ["a newer nested brainstorm", "waves.list", { ...LIST, brainstorm: { ...BRAINSTORM, version: 2 } }, "brainstorm answer version 2"],
  ["an answer without version", "brainstorm.get", { ...BRAINSTORM, version: undefined }, "version is missing"],
  ["a fractional version", "brainstorm.get", { ...BRAINSTORM, version: 1.5 }, "version 1.5 is not a positive integer"],
  ["a string version", "brainstorm.get", { ...BRAINSTORM, version: "1" }, "is not a positive integer"],
  ["null", "waves.list", null, "(answer)"],
  ["a string", "plans.get", "waves", "(answer)"],
  ["an array", "brainstorm.get", [BRAINSTORM], "(answer)"],
  ["an agent's sessionIds not an array", "waves.list", sessionIdsNotArray, "agents.rows[0].sessionIds"],
  ["an idea without parked", "brainstorm.get", ideaWithoutParked, null],
  ["a nested brainstorm's idea without parked", "waves.list", { ...LIST, brainstorm: ideaWithoutParked }, null],
  ["a parked plan", "brainstorm.get", planParked, null],
  ["a plan without factory_plans", "brainstorm.get", planWithoutFactoryPlans, null],
  ["a specification without constraints", "brainstorm.get", specificationWithoutConstraints, null],
  ["items of only meta, title and text", "brainstorm.get", oldBrainstorm, null],
  ["an idea's parked a number", "waves.list", { ...LIST, brainstorm: ideaParkedNumber }, "brainstorm.logs.idea.items[0].parked is number"],
  ["an idea without id", "brainstorm.get", ideaWithoutId, "logs.idea.items[0].id is missing"],
  ["graph nodes with span, commit and four token kinds", "brainstorm.get", graphWithNewFacts, null],
  ["a running agent's span", "waves.list", { ...LIST, brainstorm: graphWithRunningAgent }, null],
  ["a span null", "brainstorm.get", graphWithSpanNull, null],
  ["a graph node's tokens without the cache kinds", "brainstorm.get", graphWithoutCacheKinds, "graph.nodes[0].tokens.cacheWrite is missing"],
  ["a brainstorm with work", "brainstorm.get", withWork(WORK_PLAN, WORK_WAVE), null],
  ["a nested brainstorm with work", "waves.list", { ...LIST, brainstorm: withWork(WORK_PLAN, WORK_WAVE) }, null],
  ["a brainstorm without work", "brainstorm.get", brainstormWithoutWork, "work is missing"],
  ["a work state and action this frontend does not know", "brainstorm.get", workOfNewerFactory, null],
  ["the insights sample", "insights", INSIGHTS, null],
  ["insights without standstills", "insights", { ...INSIGHTS, standstills: undefined }, "standstills is missing"],
  ["insights with unknown keys", "insights", insightsExtraKeys, null],
  ["a newer insights answer", "insights", { ...INSIGHTS, version: 2 }, "the frontend is older than the factory"],
  ["the captured release status", "release.status", CAPTURED_RELEASE_STATUS, null],
  ["a release status with its last promotion", "release.status", releaseWithPromotion, null],
  ["a list of a running, a merged and an unstarted task", "tasks.list", TASKS_LIST, null],
  ["a task's state a number", "tasks.list", { tasks: [{ ...taskRow(), state: 3 }] }, "tasks[0].state is number"],
  ["the captured map.agentView", "map.agentView", CAPTURED_MAP_AGENT_VIEW, null],
  ["an unreadable map with its note", "map.agentView", { ...CAPTURED_MAP_AGENT_VIEW, parts: [], note: "No map" }, null],
  ["a whole task answered as its row alone", "tasks.get", taskRow(), "is missing"],
  ["a whole wave", "waves.get", { wave: WHOLE_WAVE, agents: LIST.agents.rows }, null],
  ["a whole wave without its task reviews", "waves.get", { wave: { ...WHOLE_WAVE, taskReviews: undefined } }, "wave.taskReviews is missing"],
  ["a wave's table", "waves.table", WAVE_TABLE, null],
  ["a wave's table without its flow", "waves.table", { ...WAVE_TABLE, flow: undefined }, "flow is missing"],
]

const SESSION_ANSWER = { version: 2, waveRows: [{ ...LIST.waves[0], endedAt: null }], activeAgents: LIST.agents.rows, cost: null, brainstormRef: null }
const SESSION_PARTS = ["waveRows", "activeAgents", "cost", "brainstormRef"] as const
type PartsCase = [name: string, parts: readonly WavesListPart[], value: unknown, problemPart: string | null]
const PARTS_CASES: PartsCase[] = [
  ["the parts asked alone", SESSION_PARTS, SESSION_ANSWER, null],
  ["one part of the full answer alone", ["waves"], { version: 1, waves: LIST.waves }, null],
  ["an answer lacking a part asked", SESSION_PARTS, { ...SESSION_ANSWER, cost: undefined }, "waves.list: cost is missing"],
  ["a malformed part asked", SESSION_PARTS, { ...SESSION_ANSWER, waveRows: [{ ...SESSION_ANSWER.waveRows[0], counts: 3 }] }, "waveRows[0].counts is number"],
  ["a wave row without its end", SESSION_PARTS, { ...SESSION_ANSWER, waveRows: LIST.waves }, "waveRows[0].endedAt is missing"],
  ["a malformed part not asked", ["waves"], { version: 2, waves: LIST.waves, agents: "none" }, "agents is string"],
  ["a newer version", ["waves"], { version: 3, waves: LIST.waves }, "the frontend is older than the factory"],
]

describe("parseFactoryAnswer of a waves.list call with parts", () => {
  it.each(PARTS_CASES)("%s", (_name, parts, value, problemPart) => {
    const parsed = parseFactoryAnswer("waves.list", value, parts)
    if (problemPart === null) expect(parsed).toEqual({ ok: true, answer: value })
    else expect(parsed).toEqual({ ok: false, problem: expect.stringContaining(problemPart) })
  })

  it("rejects a full answer that lacks a part", () => {
    expect(parseFactoryAnswer("waves.list", { version: 1, waves: LIST.waves })).toEqual({ ok: false, problem: "waves.list: orchestrators is missing" })
  })
})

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
