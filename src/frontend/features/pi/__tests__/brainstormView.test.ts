import { describe, expect, it } from "vitest"
import { isNodeFinished, type Brainstorm, type BrainstormGraph, type GraphAgent, type GraphNode, type GraphStatus } from "@/lib/domain/brainstorm"
import {
  agentLaunch, answerView, cardFacts, formatCacheShare, formatSpend, isFastLaneTask, isOpenByDefault, nodeAgents, nodeStatus, planNotesLine,
  splitPlanNotes,
} from "../brainstormView"

const node = (kind: GraphNode["kind"], id: string, state: string, from: string[] = []): GraphNode =>
  ({ kind, id, title: id, state, cost: 0, tokens: { input: 0, output: 0 }, status: "decided", needsOwner: false, from, missing: [] })
const record = (kind: GraphNode["kind"], id: string, status: GraphStatus, from: string[] = []): GraphNode =>
  ({ ...node(kind, id, "", from), state: null, status })
const NODES = {
  planBuilding: record("plan", "p1", "building"),
  planLanded: record("plan", "p2", "landed"),
  planOpen: record("plan", "p3", "open"),
  planPlanned: record("plan", "p4", "planned"),
  questionOpen: record("question", "q1", "open"),
  questionAnswered: record("question", "q2", "answered"),
  waveMerged: node("wave", "w1", "merged", ["p1"]),
  waveBuilding: node("wave", "w2", "building", ["p1"]),
  taskPending: node("task", "t1", "pending", ["w1"]),
  taskInWave: node("task", "t2", "running", ["w1"]),
  taskStandalone: node("task", "t3", "running", ["i1"]),
  idea: record("idea", "i1", "decided"),
}
const GRAPH: BrainstormGraph = { nodes: Object.values(NODES), roots: [] }

describe("nodeStatus and nodeAgents", () => {
  it.each([
    { name: "plan in factory", node: NODES.planBuilding, tone: "active", label: "in factory", agents: [] },
    { name: "plan landed", node: NODES.planLanded, tone: "done", label: "landed", agents: [] },
    { name: "open plan", node: NODES.planOpen, tone: "idle", label: "open", agents: [] },
    { name: "plan planned", node: NODES.planPlanned, tone: "idle", label: "planned", agents: [] },
    { name: "question open", node: NODES.questionOpen, tone: "idle", label: "open", agents: [] },
    { name: "question answered", node: NODES.questionAnswered, tone: "done", label: "answered", agents: [] },
    { name: "wave merged", node: NODES.waveMerged, tone: "done", label: undefined, agents: ["orchestrator:w1", "reviewer:w1"] },
    { name: "wave building", node: NODES.waveBuilding, tone: "active", label: undefined, agents: ["orchestrator:w2", "reviewer:w2"] },
    { name: "pending task", node: NODES.taskPending, tone: "idle", label: "pending", agents: [] },
    { name: "task in a wave", node: NODES.taskInWave, tone: "active", label: "running", agents: ["coder:t2"] },
    { name: "standalone task", node: NODES.taskStandalone, tone: "active", label: "running", agents: ["coder:t3", "reviewer:t3"] },
    { name: "decided idea", node: NODES.idea, tone: "done", label: "ready", agents: [] },
    { name: "decided specification", node: record("specification", "s9", "decided"), tone: "done", label: "ready", agents: [] },
    { name: "decision", node: record("decision", "d9", "decided"), tone: "done", label: "decided", agents: [] },
  ])("$name", ({ node: graphNode, tone, label, agents }) => {
    const status = nodeStatus(graphNode)
    expect(status.tone).toBe(tone)
    if (label !== undefined) expect(status.label).toBe(label)
    expect(nodeAgents(graphNode, GRAPH).map((agent) => agent.handle)).toEqual(agents)
  })
})

it("shows open and parked records as hollow", () => {
  expect(nodeStatus(record("idea", "i", "open"))).toEqual({ tone: "idle", hollow: true, label: "open" })
  expect(nodeStatus(record("idea", "i", "parked"))).toEqual({ tone: "idle", hollow: true, label: "parked" })
})

it("tells a finished record node by its status, a wave or task by its state", () => {
  expect(isNodeFinished(NODES.questionAnswered)).toBe(true)
  expect(isNodeFinished(NODES.planLanded)).toBe(true)
  expect(isNodeFinished(NODES.questionOpen)).toBe(false)
  expect(isNodeFinished({ ...NODES.waveBuilding, status: "landed" })).toBe(false)
})

describe("cardFacts", () => {
  const meta = { seq: 1, at: "", by: "" }
  const brainstorm = {
    logs: {
      idea: { seq: 1, items: [] },
      question: { seq: 1, items: [{ ...meta, id: "q1", title: "Q", text: "", from: ["i1"] }] },
      decision: { seq: 1, items: [{ ...meta, id: "d1", title: "D", text: "", priority: 0, from: ["q1"] }] },
      plan: { seq: 0, items: [] },
      specification: { seq: 0, items: [] },
    },
    graph: { nodes: [record("idea", "i1", "decided"), record("question", "q1", "answered", ["i1"]), record("decision", "d1", "landed", ["q1"])], roots: ["i1"] },
  } as unknown as Brainstorm
  const nodeOf = (id: string) => brainstorm.graph.nodes.find((candidate) => candidate.id === id)!
  const cardOf = (id: string, children: { node: GraphNode; key: string; children: [] }[] = []) => ({ key: id, node: nodeOf(id), children })

  it("counts the questions a decision closes", () => {
    expect(cardFacts(cardOf("d1"), brainstorm)).toEqual({ counts: "1 question", summary: "" })
  })

  it("counts an idea's answered questions and a plan's done waves", () => {
    const openQuestion = { key: "i1/q2", node: record("question", "q2", "open", ["i1"]), children: [] as [] }
    expect(cardFacts(cardOf("i1", [openQuestion]), brainstorm).counts).toBe("0/1 answered")
    const wave = { key: "w", node: node("wave", "w1", "merged"), children: [] as [] }
    expect(cardFacts({ key: "p", node: record("plan", "p1", "building"), children: [wave] }, brainstorm).counts).toBe("1/1 waves")
  })

  it("adds the cost of an idea's factory work and shows a specification's first requirement", () => {
    const plan = { key: "i1/p", node: { ...record("plan", "p1", "building"), cost: 1.5 }, children: [{ key: "i1/p/w", node: { ...node("wave", "w1", "merged"), cost: 1.5 }, children: [] }] }
    expect(cardFacts({ key: "i1", node: nodeOf("i1"), children: [plan, plan] }, brainstorm).counts).toBe("$1.50")
    const withSpec = { ...brainstorm, logs: { ...brainstorm.logs, specification: { seq: 1, items: [{ ...meta, id: "s1", requirements: ["Ship it", "More"] }] } } } as unknown as Brainstorm
    expect(cardFacts({ key: "s1", node: record("specification", "s1", "decided"), children: [] }, withSpec).summary).toBe("Ship it")
  })

  it("folds a question's decision children into it, keeping the decisions' children", () => {
    const raised = { key: "q1/d1/q3", node: record("question", "q3", "open", ["d1"]), children: [] }
    const decision = { key: "q1/d1", node: nodeOf("d1"), children: [raised] }
    const followUp = { key: "q1/q4", node: record("question", "q4", "open", ["q1"]), children: [] }
    const view = answerView({ key: "q1", node: nodeOf("q1"), children: [decision, followUp] })
    expect(view.decisions.map((entry) => entry.id)).toEqual(["d1"])
    expect(view.children).toEqual([followUp, raised])
  })

  it("tells a fast-lane task from one in a wave", () => {
    const graph: BrainstormGraph = { nodes: [node("wave", "w1", "building"), node("task", "t1", "running", ["w1"]), node("task", "t2", "running", ["i1"])], roots: [] }
    expect(graph.nodes.slice(1).map((task) => isFastLaneTask(task, graph))).toEqual([false, true])
  })
})

describe("isOpenByDefault", () => {
  it.each([
    { name: "building plan", node: record("plan", "p", "building"), isOpen: true },
    { name: "open idea", node: record("idea", "i", "open"), isOpen: true },
    { name: "landed plan", node: record("plan", "p", "landed"), isOpen: false },
    { name: "parked idea", node: record("idea", "i", "parked"), isOpen: false },
    { name: "answered question", node: record("question", "q", "answered"), isOpen: false },
    { name: "running wave", node: node("wave", "w", "building"), isOpen: false },
    { name: "running task", node: node("task", "t", "running"), isOpen: false },
  ])("$name", ({ node: graphNode, isOpen }) => {
    expect(isOpenByDefault(graphNode)).toBe(isOpen)
  })
})

describe("plan notes", () => {
  const item = (id: string, by: string, fields: object = {}) => ({ id, seq: 1, at: "", by, from: ["p1"], ...fields })
  const brainstorm = {
    logs: {
      decision: { seq: 1, items: [item("dOrch", "orchestrator"), item("dArch", "architect"), item("dUser", "user"), item("dSup", "supervisor")] },
      point: { seq: 1, items: [item("pt1", "factory", { state: "open" }), item("pt2", "factory", { state: "closed" })] },
      feedback: { seq: 1, items: [item("f1", "coder")] },
    },
  } as unknown as Brainstorm
  const leaf = (graphNode: GraphNode) => ({ key: `p1/${graphNode.id}`, node: graphNode, children: [] })
  const plan = record("plan", "p1", "building")
  const children = [
    leaf(record("feedback", "f1", "decided", ["p1"])),
    leaf(record("decision", "dOrch", "decided", ["p1"])),
    leaf(record("decision", "dUser", "decided", ["p1"])),
    leaf(record("point", "pt1", "decided", ["p1"])),
    leaf(node("wave", "w1", "building", ["p1"])),
    leaf(record("decision", "dSup", "decided", ["p1"])),
    leaf(record("specification", "s1", "decided", ["p1"])),
    leaf(record("decision", "dArch", "decided", ["p1"])),
    leaf(node("agent", "architect:p1", "done", ["p1"])),
    leaf(record("point", "pt2", "decided", ["p1"])),
  ]

  it("folds a plan's points, decisions on the owner's behalf and feedback into its notes, in that order", () => {
    const split = splitPlanNotes(plan, children, brainstorm)
    expect(split.notes.map((note) => note.id)).toEqual(["pt1", "pt2", "dOrch", "dArch", "f1"])
    expect(split.children.map((child) => child.node.id)).toEqual(["dUser", "w1", "dSup", "s1", "architect:p1"])
  })

  it("keeps every child of a card other than a plan", () => {
    expect(splitPlanNotes(record("idea", "i1", "decided"), children, brainstorm)).toEqual({ notes: [], children })
  })

  it("counts points, decisions and feedback in that order, only the non-zero ones", () => {
    const { notes } = splitPlanNotes(plan, children, brainstorm)
    expect(planNotesLine(notes, brainstorm)).toBe("2 points (1 open) · 2 decisions · 1 feedback")
    expect(planNotesLine(notes.filter((note) => note.kind === "decision"), brainstorm)).toBe("2 decisions")
    expect(planNotesLine([], brainstorm)).toBe("")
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
    expect(formatSpend({ ...record("idea", "i", "open"), cost: 0.5 })).toBe("$0.50")
    expect(formatSpend(record("idea", "i", "open"))).toBeNull()
  })
})
