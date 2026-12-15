// The plan card's tree (contract plan-tree-model) through brainstormOverview's PlanCard.tree: placement by `from`, statuses,
// summaries, spans and commits, and an older answer without time, cache kinds or commit.
import type { BrainstormRecordName, GraphNodeKind, GraphStatus } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import { narrowBrainstorm, type Brainstorm, type BrainstormGraphNode, type BrainstormItem } from "@/lib/domain/brainstorm"
import { brainstormOverview, type PlanCard } from "../brainstormOverview"

// The release sample carries no time, commit or cache kinds of its own: every timed or committed node is built here.
const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const sampleItem = <R extends BrainstormRecordName>(record: R): BrainstormItem<R> => {
  const [item] = SAMPLE.logs[record].items
  if (item === undefined) throw new Error(`the sample has no ${record} item`)
  return item
}
const SAMPLE_NODE = SAMPLE.graph.nodes[0]
const SAMPLE_AGENT = SAMPLE.graph.nodes.find((node) => node.agent !== undefined)?.agent
if (SAMPLE_AGENT === undefined) throw new Error("the sample has no agent node")
const { seq, at, by } = sampleItem("idea")

const TOKENS = { input: 10, output: 5, cacheRead: 100, cacheWrite: 20 }
const timesTokens = (count: number) =>
  ({ input: count * TOKENS.input, output: count * TOKENS.output, cacheRead: count * TOKENS.cacheRead, cacheWrite: count * TOKENS.cacheWrite })
const START = "2025-01-01T10:00:00.000Z"
const ms = (iso: string) => Date.parse(iso)

const plan = (id: string): BrainstormItem<"plan"> =>
  ({ ...sampleItem("plan"), id, plan_name: id, approved: "yes", factory_plans: ["repo/plan"], priority: 0, from: [] })
const specification = (id: string, planName: string): BrainstormItem<"specification"> =>
  ({ ...sampleItem("specification"), id, plan_name: planName, title: id, repo: "", priority: 0, from: [] })
const point = (id: string, state: BrainstormItem<"point">["state"], from: string[]): BrainstormItem<"point"> =>
  ({ seq, at, by, id, key: id, kind: "minor", state, text: "", file: "", line: 0, waveId: "", wave: "", task: "", why: "", from })

const graphNode = (kind: string, id: string, from: string[], fields: Partial<BrainstormGraphNode> = {}): BrainstormGraphNode => ({
  ...SAMPLE_NODE, kind: kind as GraphNodeKind, id, title: id, state: null, cost: 1, tokens: TOKENS, from, status: "open",
  needsOwner: false, agent: undefined, time: undefined, commit: undefined, ...fields,
})
const agentNode = (id: string, role: string, from: string, fields: Partial<BrainstormGraphNode> = {}) =>
  graphNode("agent", id, [from], { agent: { ...SAMPLE_AGENT, handle: `handle-${id}`, role: role as typeof SAMPLE_AGENT.role }, ...fields })

function brainstormOf(
  items: { plan: BrainstormItem<"plan">[]; specification: BrainstormItem<"specification">[]; point?: BrainstormItem<"point">[] },
  extraNodes: BrainstormGraphNode[], planStatus: GraphStatus = "building",
): Brainstorm {
  const logs = Object.fromEntries(Object.keys(SAMPLE.logs).map((record) =>
    [record, { seq: 1, items: (items as Partial<Record<string, unknown[]>>)[record] ?? [] }])) as Brainstorm["logs"]
  const recordNodes = [
    ...items.plan.map((item) => graphNode("plan", item.id, [], { status: planStatus })),
    ...items.specification.map((item) => graphNode("specification", item.id, [])),
    ...(items.point ?? []).map((item) => graphNode("point", item.id, item.from ?? [])),
  ]
  return { ...SAMPLE, logs, graph: { nodes: [...recordNodes, ...extraNodes], roots: [] } }
}

const branchById = (card: PlanCard, id: string) => {
  const branch = card.tree.branches.find((candidate) => candidate.id === id)
  if (branch === undefined) throw new Error(`no branch ${id}`)
  return branch
}

const planCardOf = (brainstorm: Brainstorm): PlanCard => {
  const card = brainstormOverview(brainstorm).flatMap((section) => section.cards).find((candidate) => candidate.kind === "plan")
  if (card === undefined) throw new Error("no plan card")
  return card as PlanCard
}

/** A plan "p" with specification "s1" (wave w1: task t1 merged, task t2 running) and a minors wave "wm", timed and committed. */
function timedBrainstorm(): Brainstorm {
  return brainstormOf(
    {
      plan: [plan("p")], specification: [specification("s1", "p")],
      point: [point("open-on-spec", "open", ["s1"]), point("closed-on-spec", "closed", ["s1"]), point("open-on-plan", "open", ["p"])],
    },
    [
      graphNode("wave", "w1", ["s1"], { state: "building", time: { started: START, ended: null }, cost: 2 }),
      graphNode("task", "t1", ["w1"], {
        state: "done", time: { started: "2025-01-01T10:05:00.000Z", ended: "2025-01-01T10:30:00.000Z" },
        commit: { hash: "abc1234", title: "t1 lands" },
      }),
      graphNode("task", "t2", ["w1"], { state: "running", time: { started: "2025-01-01T10:10:00.000Z", ended: null } }),
      agentNode("orch", "orchestrator", "w1", { title: "orchestrating", time: { started: START, ended: null } }),
      agentNode("coder1", "coder", "t1", { title: "coder one", time: { started: "2025-01-01T10:05:00.000Z", ended: "2025-01-01T10:25:00.000Z" } }),
      agentNode("coder2", "coder", "t2", { title: "coder two", time: { started: "2025-01-01T10:10:00.000Z", ended: null } }),
      agentNode("arch", "architect", "p", { title: "architect", time: { started: "2025-01-01T09:00:00.000Z", ended: "2025-01-01T09:30:00.000Z" } }),
      graphNode("wave", "wm", ["p"], {
        state: "merged", cost: 3, time: { started: "2025-01-01T11:00:00.000Z", ended: "2025-01-01T12:00:00.000Z" },
      }),
      agentNode("rev", "reviewer", "wm", { title: "reviewing", time: { started: "2025-01-01T11:30:00.000Z", ended: "2025-01-01T11:50:00.000Z" } }),
    ],
  )
}

describe("a plan card's tree", () => {
  it("places agents, tasks and waves in the branch their `from` names", () => {
    const card = planCardOf(timedBrainstorm())
    const { tree } = card
    expect(tree.agents.map((agent) => agent.handle)).toEqual(["handle-arch"])
    expect(tree.branches.map((branch) => [branch.kind, branch.id, branch.specification?.id ?? null]))
      .toEqual([["minors", "wm", null], ["specification", "s1", "s1"]])
    const [specificationBranch, minorsBranch] = [branchById(card, "s1"), branchById(card, "wm")]
    expect(specificationBranch.agents.map((agent) => agent.handle)).toEqual(["handle-orch"])
    expect(specificationBranch.tasks.map((task) => [task.id, task.agents.map((agent) => agent.handle)]))
      .toEqual([["t1", ["handle-coder1"]], ["t2", ["handle-coder2"]]])
    expect(minorsBranch.agents.map((agent) => agent.handle)).toEqual(["handle-rev"])
    expect(minorsBranch.tasks).toEqual([])
  })

  it("places an architect serving one specification on that specification's branch, before its waves' agents", () => {
    const brainstorm = brainstormOf({ plan: [plan("p")], specification: [specification("s1", "p")] }, [
      graphNode("wave", "w1", ["s1"], { state: "building", time: { started: START, ended: null } }),
      agentNode("orch", "orchestrator", "w1"),
      agentNode("arch", "architect", "s1"),
    ])
    const { tree } = planCardOf(brainstorm)
    expect(tree.agents).toEqual([])
    expect(tree.branches[0].agents.map((agent) => agent.handle)).toEqual(["handle-arch", "handle-orch"])
  })

  it("leaves orchestrator and reviewer names empty and keeps the others' titles", () => {
    const { tree } = planCardOf(timedBrainstorm())
    const names = [...tree.agents, ...tree.branches.flatMap((branch) => [...branch.agents, ...branch.tasks.flatMap((task) => task.agents)])]
      .map((agent) => [agent.role, agent.name])
    expect(names).toEqual([["architect", "architect"], ["reviewer", ""], ["orchestrator", ""], ["coder", "coder one"], ["coder", "coder two"]])
  })

  it("derives statuses: agents from time alone, tasks and waves from their state", () => {
    const card = planCardOf(timedBrainstorm())
    const { tree } = card
    const [specificationBranch, minorsBranch] = [branchById(card, "s1"), branchById(card, "wm")]
    expect(specificationBranch.agents[0].status).toBe("running")
    expect(specificationBranch.tasks.map((task) => [task.status, task.agents[0].status])).toEqual([["done", "done"], ["running", "running"]])
    expect([specificationBranch.status, minorsBranch.status, tree.status]).toEqual(["running", "done", "running"])
  })

  it("takes a multi-wave specification's status from its latest-started wave and `landed` as done", () => {
    const waves = [
      graphNode("wave", "w-late", ["s1"], { state: "blocked", time: { started: "2025-01-02T00:00:00.000Z", ended: null } }),
      graphNode("wave", "w-early", ["s1"], { state: "merged", time: { started: START, ended: "2025-01-01T11:00:00.000Z" } }),
    ]
    const brainstorm = brainstormOf({ plan: [plan("p")], specification: [specification("s1", "p")] }, waves)
    expect(planCardOf(brainstorm).tree.branches[0].status).toBe("blocked")
    const landed = { ...brainstorm, graph: { ...brainstorm.graph, nodes: brainstorm.graph.nodes.map((node) =>
      node.id === "s1" ? { ...node, status: "landed" as GraphStatus } : node) } }
    expect(planCardOf(landed).tree.branches[0].status).toBe("done")
  })

  it("sums figures over the agents below: a running branch's span stays open, the plan spans every node below it", () => {
    const card = planCardOf(timedBrainstorm())
    const { tree } = card
    const [specificationBranch, minorsBranch] = [branchById(card, "s1"), branchById(card, "wm")]
    expect(specificationBranch.summary).toEqual({
      span: { startedMs: ms(START), endedMs: null }, tasksDone: 1, tasksTotal: 2, openPoints: 1, tokens: timesTokens(3), cost: 3,
    })
    expect(minorsBranch.summary.span).toEqual({ startedMs: ms("2025-01-01T11:00:00.000Z"), endedMs: ms("2025-01-01T12:00:00.000Z") })
    expect(tree.summary).toEqual({
      span: { startedMs: ms("2025-01-01T09:00:00.000Z"), endedMs: null }, tasksDone: 1, tasksTotal: 2, openPoints: 1, tokens: timesTokens(5), cost: 5,
    })
  })

  it("carries task commits and the plan's landing commit", () => {
    const brainstorm = timedBrainstorm()
    const landing = { hash: "def5678", title: "plan lands" }
    const landed = { ...brainstorm, graph: { ...brainstorm.graph, nodes: brainstorm.graph.nodes.map((node) =>
      node.id === "p" ? { ...node, status: "landed" as GraphStatus, commit: landing } : node) } }
    const { tree } = planCardOf(landed)
    expect(tree.branches.find((branch) => branch.id === "s1")?.tasks.map((task) => task.commit)).toEqual([{ hash: "abc1234", title: "t1 lands" }, null])
    expect([tree.landing, tree.status]).toEqual([landing, "done"])
  })

  it("builds an older answer without time, cache kinds or commit with nulls", () => {
    const olderTokens = { input: 10, output: 5 }
    const brainstorm = brainstormOf({ plan: [plan("p")], specification: [specification("s1", "p")] }, [
      graphNode("wave", "w1", ["s1"], { state: "building", tokens: olderTokens }),
      graphNode("task", "t1", ["w1"], { state: "done", tokens: olderTokens }),
      agentNode("coder1", "coder", "t1", { tokens: olderTokens }),
    ])
    const { tree } = planCardOf(brainstorm)
    const [branch] = tree.branches
    const [coder] = branch.tasks[0].agents
    expect([coder.status, coder.span, coder.tokens]).toEqual(["waiting", null, { ...olderTokens, cacheRead: null, cacheWrite: null }])
    expect([branch.summary.span, branch.summary.tokens?.cacheRead, branch.tasks[0].commit, tree.landing]).toEqual([null, null, null, null])
  })

  it("gives a plan not started no branch agents, no tasks and no spans", () => {
    const { tree } = planCardOf(brainstormOf({ plan: [plan("p")], specification: [specification("s1", "p")] }, [], "planned"))
    expect(tree.branches.map((branch) => [branch.status, branch.agents, branch.tasks, branch.summary.span])).toEqual([["waiting", [], [], null]])
    expect([tree.status, tree.summary.span, tree.agents]).toEqual(["waiting", null, []])
  })

  it("places a wave naming the plan and a specification only under that specification, a wave naming none as minors", () => {
    const brainstorm = brainstormOf({ plan: [plan("p")], specification: [specification("s1", "p"), specification("s2", "p")] }, [
      graphNode("wave", "w1", ["p", "s1"], { state: "building" }),
      graphNode("wave", "w12", ["p", "s2", "s1"], { state: "building" }),
      graphNode("wave", "wm", ["p"], { state: "building" }),
    ])
    const card = planCardOf(brainstorm)
    expect(card.tree.branches.map((branch) => [branch.kind, branch.id])).toEqual([["specification", "s1"], ["specification", "s2"], ["minors", "wm"]])
    expect(branchById(card, "s1").summary.tasksTotal).toBe(0)
  })

  it("orders merged branches by merge time, then the others by start time", () => {
    const span = (started: string, ended: string | null) => ({ started: `2025-01-01T${started}:00.000Z`, ended: ended && `2025-01-01T${ended}:00.000Z` })
    const brainstorm = brainstormOf(
      { plan: [plan("p")], specification: ["running-early", "merged-late", "running-late", "waiting", "merged-early"].map((id) => specification(id, "p")) },
      [
        graphNode("wave", "w-running-early", ["p", "running-early"], { state: "building", time: span("09:00", null) }),
        graphNode("wave", "w-merged-late", ["p", "merged-late"], { state: "merged", time: span("08:00", "12:00") }),
        graphNode("wave", "w-running-late", ["p", "running-late"], { state: "building", time: span("11:00", null) }),
        graphNode("wave", "w-merged-early", ["p", "merged-early"], { state: "merged", time: span("10:00", "10:30") }),
        graphNode("wave", "w-minors", ["p"], { state: "building", time: span("10:00", null) }),
      ],
    )
    expect(planCardOf(brainstorm).tree.branches.map((branch) => branch.id))
      .toEqual(["merged-early", "merged-late", "running-early", "w-minors", "running-late", "waiting"])
  })

  it("sums a plan of two specifications, a minors wave and shared architects to each agent once", () => {
    const sharedFrom = ["w1", "w2"]
    const brainstorm = brainstormOf({ plan: [plan("p")], specification: [specification("s1", "p"), specification("s2", "p")] }, [
      graphNode("wave", "w1", ["p", "s1"], { state: "building", cost: 100 }),
      graphNode("wave", "w2", ["p", "s2"], { state: "building", cost: 100 }),
      graphNode("wave", "wm", ["p"], { state: "building", cost: 100 }),
      graphNode("task", "t1", ["w1"], { state: "running" }),
      graphNode("agent", "arch", sharedFrom, { agent: { ...SAMPLE_AGENT, handle: "handle-arch", role: "architect" }, cost: 4 }),
      graphNode("agent", "plan-orch", sharedFrom, { agent: { ...SAMPLE_AGENT, handle: "handle-plan-orch", role: "orchestrator" }, cost: 2 }),
      agentNode("orch1", "orchestrator", "w1", { cost: 1 }),
      agentNode("coder1", "coder", "t1", { cost: 3 }),
      agentNode("orch2", "orchestrator", "w2", { cost: 1 }),
      agentNode("revm", "reviewer", "wm", { cost: 0.5 }),
    ])
    const card = planCardOf(brainstorm)
    expect(card.tree.agents.map((agent) => agent.handle)).toEqual(["handle-arch", "handle-plan-orch"])
    expect(card.tree.branches.map((branch) => [branch.id, branch.summary.cost])).toEqual([["s1", 4], ["s2", 1], ["wm", 0.5]])
    expect([card.tree.summary.cost, card.tree.summary.tokens]).toEqual([11.5, timesTokens(6)])
  })
})
