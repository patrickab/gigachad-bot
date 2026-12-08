import { describe, expect, it } from "vitest"
import type { Brainstorm, BrainstormGraph, BrainstormRef, GraphAgent, GraphNode } from "@/lib/domain/brainstorm"
import { agentLaunch, answerView, cardFacts, formatCacheShare, formatSpend, isFastLaneTask, isOpenByDefault, nodeAgents, nodeStatus } from "../brainstormView"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const node = (kind: GraphNode["kind"], id: string, state: string, from: string[] = []): GraphNode =>
  ({ kind, id, title: id, state, cost: 0, tokens: { input: 0, output: 0 }, status: "decided", needsOwner: false, from })
const NODES = {
  planFactory: node("plan", "p1", "factory"),
  planLanded: node("plan", "p2", "landed"),
  planBrainstorm: node("plan", "p3", "brainstorm"),
  planPlanned: node("plan", "p4", "planned"),
  questionOpen: node("question", "q1", "open"),
  questionAnswered: node("question", "q2", "answered"),
  waveMerged: node("wave", "w1", "merged", ["p1"]),
  waveBuilding: node("wave", "w2", "building", ["p1"]),
  taskPending: node("task", "t1", "pending", ["w1"]),
  taskInWave: node("task", "t2", "running", ["w1"]),
  taskStandalone: node("task", "t3", "running", ["i1"]),
  idea: node("idea", "i1", "brainstorm"),
}
const GRAPH: BrainstormGraph = { nodes: Object.values(NODES), roots: [] }

describe("nodeStatus and nodeAgents", () => {
  it.each([
    { name: "plan in factory", node: NODES.planFactory, tone: "active", label: "in factory", agents: ["planner:repo/p1"] },
    { name: "plan landed", node: NODES.planLanded, tone: "done", label: "landed", agents: ["planner:repo/p2"] },
    { name: "plan brainstorm", node: NODES.planBrainstorm, tone: "idle", label: "brainstorm", agents: [] },
    { name: "plan planned", node: NODES.planPlanned, tone: "idle", label: "planned", agents: ["planner:repo/p4"] },
    { name: "question open", node: NODES.questionOpen, tone: "idle", label: "open", agents: [] },
    { name: "question answered", node: NODES.questionAnswered, tone: "done", label: "answered", agents: [] },
    { name: "wave merged", node: NODES.waveMerged, tone: "done", label: undefined, agents: ["orchestrator:w1", "reviewer:w1"] },
    { name: "wave building", node: NODES.waveBuilding, tone: "active", label: undefined, agents: ["orchestrator:w2", "reviewer:w2"] },
    { name: "pending task", node: NODES.taskPending, tone: "idle", label: "pending", agents: [] },
    { name: "task in a wave", node: NODES.taskInWave, tone: "active", label: "running", agents: ["coder:t2"] },
    { name: "standalone task", node: NODES.taskStandalone, tone: "active", label: "running", agents: ["coder:t3", "reviewer:t3"] },
    { name: "idea without open questions", node: NODES.idea, tone: "done", label: "ready", agents: [] },
    { name: "decision without work", node: node("decision", "d9", "brainstorm"), tone: "done", label: "decided", agents: [] },
  ])("$name", ({ node: graphNode, tone, label, agents }) => {
    const status = nodeStatus(graphNode)
    expect(status.tone).toBe(tone)
    if (label !== undefined) expect(status.label).toBe(label)
    expect(nodeAgents(graphNode, GRAPH, REF).map((agent) => agent.handle)).toEqual(agents)
  })
})

it("shows an idea with an open question as not yet ready", () => {
  const open = { key: "i1/q1", node: NODES.questionOpen, children: [] }
  expect(nodeStatus(NODES.idea, [open])).toMatchObject({ tone: "idle", label: "brainstorm" })
})

describe("cardFacts", () => {
  const meta = { seq: 1, at: "", by: "" }
  const brainstorm = {
    logs: {
      idea: { seq: 1, items: [] },
      question: { seq: 1, items: [{ ...meta, id: "q1", title: "Q", text: "", idea: ["i1"], state: "answered" }] },
      decision: { seq: 1, items: [{ ...meta, id: "d1", title: "D", text: "", closes_questions: ["q1"], ideas: [], priority: 0 }] },
      plan: { seq: 0, items: [] },
      specification: { seq: 0, items: [] },
    },
    graph: { nodes: [node("idea", "i1", "brainstorm"), node("question", "q1", "answered", ["i1"]), node("decision", "d1", "landed")], roots: ["i1", "d1"] },
  } as unknown as Brainstorm
  const nodeOf = (id: string) => brainstorm.graph.nodes.find((candidate) => candidate.id === id)!
  const cardOf = (id: string, children: { node: GraphNode; key: string; children: [] }[] = []) => ({ key: id, node: nodeOf(id), children })

  it("names only the parents a nested card does not sit under", () => {
    const twoParents = { ...node("question", "q1", "open", ["i1", "i2"]) }
    const facts = cardFacts({ key: "i1/q1", node: twoParents, children: [] }, brainstorm)
    expect(facts.references).toEqual([])
    const withTitles = { ...brainstorm, graph: { ...brainstorm.graph, nodes: [...brainstorm.graph.nodes, node("idea", "i2", "brainstorm")] } }
    expect(cardFacts({ key: "i1/q1", node: twoParents, children: [] }, withTitles).references).toMatchObject([{ label: "also under", id: "i2" }])
    expect(cardFacts(cardOf("d1"), brainstorm)).toMatchObject({ counts: "1 question", references: [], summary: "" })
  })

  it("counts an idea's answered questions and a plan's done waves", () => {
    const openQuestion = { key: "i1/q2", node: node("question", "q2", "open", ["i1"]), children: [] as [] }
    expect(cardFacts(cardOf("i1", [openQuestion]), brainstorm).counts).toBe("0/1 answered")
    const wave = { key: "w", node: node("wave", "w1", "merged"), children: [] as [] }
    expect(cardFacts({ key: "p", node: node("plan", "p1", "factory"), children: [wave] }, brainstorm).counts).toBe("1/1 waves")
  })

  it("adds the cost of an idea's factory work and shows a specification's first requirement", () => {
    const plan = { key: "i1/p", node: { ...node("plan", "p1", "factory"), cost: 1.5 }, children: [{ key: "i1/p/w", node: { ...node("wave", "w1", "merged"), cost: 1.5 }, children: [] }] }
    expect(cardFacts({ key: "i1", node: nodeOf("i1"), children: [plan, plan] }, brainstorm).counts).toBe("$1.50")
    const withSpec = { ...brainstorm, logs: { ...brainstorm.logs, specification: { seq: 1, items: [{ ...meta, id: "s1", requirements: ["Ship it", "More"] }] } } } as unknown as Brainstorm
    expect(cardFacts({ key: "s1", node: node("specification", "s1", "brainstorm"), children: [] }, withSpec).summary).toBe("Ship it")
  })

  it("folds the decision that closes a question into it, keeping the decision's children", () => {
    const raised = { key: "q1/d1/q3", node: node("question", "q3", "open", ["d1"]), children: [] }
    const decision = { key: "q1/d1", node: nodeOf("d1"), children: [raised] }
    const other = { key: "q1/d2", node: node("decision", "d2", "brainstorm", ["q1"]), children: [] }
    const view = answerView({ key: "q1", node: nodeOf("q1"), children: [decision, other] }, brainstorm)
    expect(view.decisions.map((entry) => entry.id)).toEqual(["d1"])
    expect(view.children).toEqual([other, raised])
  })

  it("tells a fast-lane task from one in a wave", () => {
    const graph: BrainstormGraph = { nodes: [node("wave", "w1", "building"), node("task", "t1", "running", ["w1"]), node("task", "t2", "running", ["i1"])], roots: [] }
    expect(graph.nodes.slice(1).map((task) => isFastLaneTask(task, graph))).toEqual([false, true])
  })
})

describe("isOpenByDefault", () => {
  it.each([
    { name: "open plan", node: node("plan", "p", "factory"), isOpen: true },
    { name: "idea in brainstorm", node: node("idea", "i", "brainstorm"), isOpen: true },
    { name: "landed plan", node: node("plan", "p", "landed"), isOpen: false },
    { name: "parked idea", node: { ...node("idea", "i", "brainstorm"), status: "parked" as const }, isOpen: false },
    { name: "landed status", node: { ...node("decision", "d", "factory"), status: "landed" as const }, isOpen: false },
    { name: "running wave", node: node("wave", "w", "building"), isOpen: false },
    { name: "running task", node: node("task", "t", "running"), isOpen: false },
  ])("$name", ({ node: graphNode, isOpen }) => {
    expect(isOpenByDefault(graphNode)).toBe(isOpen)
  })
})

describe("agent views", () => {
  const agent: GraphAgent = { role: "coder", tier: "small", model: "anthropic/claude-sonnet", thinking: "high", cacheShare: 0.856, handle: "coder:t1" }

  it("shows an agent's launch without the provider, its cache share and its state", () => {
    expect(agentLaunch(agent)).toBe("small · claude-sonnet · high")
    expect(agentLaunch({ ...agent, tier: null, model: null, thinking: null })).toBeNull()
    expect(formatCacheShare(agent)).toBe("86% cache")
    expect(formatCacheShare({ ...agent, cacheShare: null })).toBe("")
    expect(nodeStatus(node("agent", "coder:t1", "running"))).toMatchObject({ tone: "active", label: "running" })
  })

  it("formats tokens and cost, cost alone without tokens, nothing without spend", () => {
    expect(formatSpend({ ...node("agent", "a", "done"), cost: 0.12, tokens: { input: 1200, output: 34 } })).toBe("↑1.2k ↓34 · $0.12")
    expect(formatSpend({ ...node("idea", "i", "brainstorm"), cost: 0.5 })).toBe("$0.50")
    expect(formatSpend(node("idea", "i", "brainstorm"))).toBeNull()
  })
})
