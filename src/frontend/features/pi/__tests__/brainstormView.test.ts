import { describe, expect, it } from "vitest"
import type { BrainstormGraph, BrainstormRef, GraphNode } from "@/lib/domain/brainstorm"
import { nodeAgents, nodeStatus } from "../brainstormView"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const node = (kind: GraphNode["kind"], id: string, state: string, from: string[] = []): GraphNode =>
  ({ kind, id, title: id, state, cost: 0, from })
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
    { name: "plan in factory", node: NODES.planFactory, tone: "active", label: "running", agents: ["planner:repo/p1"] },
    { name: "plan landed", node: NODES.planLanded, tone: "done", label: "landed", agents: ["planner:repo/p2"] },
    { name: "plan brainstorm", node: NODES.planBrainstorm, tone: "idle", label: "brainstorm", agents: [] },
    { name: "plan planned", node: NODES.planPlanned, tone: "idle", label: "planned", agents: ["planner:repo/p4"] },
    { name: "question open", node: NODES.questionOpen, tone: "attention", label: "open", agents: [] },
    { name: "question answered", node: NODES.questionAnswered, tone: "done", label: "answered", agents: [] },
    { name: "wave merged", node: NODES.waveMerged, tone: "done", label: undefined, agents: ["orchestrator:w1", "reviewer:w1"] },
    { name: "wave building", node: NODES.waveBuilding, tone: "active", label: undefined, agents: ["orchestrator:w2", "reviewer:w2"] },
    { name: "pending task", node: NODES.taskPending, tone: "idle", label: "pending", agents: [] },
    { name: "task in a wave", node: NODES.taskInWave, tone: "active", label: "running", agents: ["coder:t2"] },
    { name: "standalone task", node: NODES.taskStandalone, tone: "active", label: "running", agents: ["coder:t3", "reviewer:t3"] },
    { name: "idea", node: NODES.idea, tone: "idle", label: "brainstorm", agents: [] },
  ])("$name", ({ node: graphNode, tone, label, agents }) => {
    const status = nodeStatus(graphNode)
    expect(status.tone).toBe(tone)
    if (label !== undefined) expect(status.label).toBe(label)
    expect(nodeAgents(graphNode, GRAPH, REF).map((agent) => agent.handle)).toEqual(agents)
  })
})
