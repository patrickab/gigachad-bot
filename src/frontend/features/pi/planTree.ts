// A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model).
// - Pure, no React; filled into every plan card by brainstormOverview.ts, rendered by PlanTree.tsx
// - Association only from graph `from` (contract plan-tree-graph); nothing inferred from ids, titles or times
// - Holds no clock time, duration text or pixel offset: the view derives offsets from spans on the plan's axis and now
// - Missing facts never throw: absent `time`, cache kinds or `commit` (older factory answer) become null
// - Statuses: an agent's from its `time` alone; a task's and wave's from their state; a branch takes its latest-started wave's

import { TIERS, type AgentType, type GraphCommit, type GraphTime, type Tier } from "agent-factory/answers"
import type {
  BrainstormGraphNode, BrainstormGraphTokens, BrainstormPoint, BrainstormSpecification,
} from "@/lib/domain/brainstorm"

/** running: started, not ended; waiting: not started; done: ended (merged, done, landed). */
export type TreeStatus = "running" | "waiting" | "done" | "cancelled" | "blocked"
/** Epoch milliseconds of a graph `time`; endedMs null while running (the view draws it to now). */
export interface TreeSpan { startedMs: number; endedMs: number | null }
/** input = uncached input; cacheRead/cacheWrite null when the factory did not report them (older answer). */
export interface TreeTokens { input: number; output: number; cacheRead: number | null; cacheWrite: number | null }

export interface PlanTreeAgent {
  /** Opens the floating agent window (contract agent-window). */
  handle: string
  role: AgentType
  /** null also for a tier the frontend does not know. */
  tier: Tier | null
  /** The graph node's title; "" for orchestrator and reviewer. */
  name: string
  status: TreeStatus
  /** null: the node carries no `time` (older answer): no bar. */
  span: TreeSpan | null
  tokens: TreeTokens | null
  /** Dollars, unrounded; null unknown. */
  cost: number | null
}
export interface PlanTreeTask {
  id: string
  title: string
  status: TreeStatus
  /** Set once its code merged. */
  commit: GraphCommit | null
  /** Its coder and documenter rows, graph order. */
  agents: PlanTreeAgent[]
}
/** The figures of a plan or branch row. */
export interface PlanTreeSummary {
  /** Earliest started, latest ended over the nodes below carrying time; endedMs null while any of them runs; null when none carries time. */
  span: TreeSpan | null
  tasksDone: number
  tasksTotal: number
  openPoints: number
  tokens: TreeTokens | null
  cost: number | null
}
export interface PlanTreeBranch {
  /** The specification record id; the wave id for a minors branch. */
  id: string
  kind: "specification" | "minors"
  /** Specification title; the wave's title for minors. */
  title: string
  /** The record its row edits and opens; null for minors. */
  specification: BrainstormSpecification | null
  status: TreeStatus
  summary: PlanTreeSummary
  /** Agents placed on its specification node (an architect serving only it), then orchestrators, scouts, reviewers of its waves, graph order. */
  agents: PlanTreeAgent[]
  /** Tasks of its waves, graph order. */
  tasks: PlanTreeTask[]
}
export interface PlanTree {
  status: TreeStatus
  summary: PlanTreeSummary
  /** Agents placed on the plan record node itself (architect or plan scouts serving none or several specifications). */
  agents: PlanTreeAgent[]
  /** The plan's specifications in log order, then its minors waves in graph order. */
  branches: PlanTreeBranch[]
  /** The landing commit once the plan landed. */
  landing: GraphCommit | null
}

/** The indexed brainstorm graph; both maps in graph order. */
export interface PlanTreeGraph {
  nodeById: ReadonlyMap<string, BrainstormGraphNode>
  /** The nodes whose `from` names the key. */
  childrenById: ReadonlyMap<string, readonly BrainstormGraphNode[]>
}
/** What a plan's tree is built from. */
export interface PlanTreeSource {
  plan: BrainstormGraphNode
  /** The plan's specifications, log order. */
  specifications: readonly { item: BrainstormSpecification; node: BrainstormGraphNode }[]
  /** The points reaching the plan card. */
  planPoints: readonly BrainstormPoint[]
  /** Every point of the brainstorm's log. */
  points: readonly BrainstormPoint[]
}

const STATUS_BY_STATE: Record<string, TreeStatus> = {
  merged: "done", done: "done", landed: "done", cancelled: "cancelled", blocked: "blocked", queued: "waiting", pending: "waiting",
}
/** Roles whose live status stays in `state`: their rows carry no name. */
const UNNAMED_ROLES: ReadonlySet<AgentType> = new Set(["orchestrator", "reviewer"])

export const tierOf = (tier: string | null): Tier | null => TIERS.find((known) => known === tier) ?? null

const stateStatus = (node: BrainstormGraphNode): TreeStatus => (node.state === null ? "waiting" : STATUS_BY_STATE[node.state] ?? "running")

function agentStatus(time: GraphTime | undefined): TreeStatus {
  if (time === undefined) return "waiting"
  return time.ended === null ? "running" : "done"
}

function spanOf(time: GraphTime | undefined): TreeSpan | null {
  if (time === undefined) return null
  return { startedMs: Date.parse(time.started), endedMs: time.ended === null ? null : Date.parse(time.ended) }
}

function treeTokens(tokens: BrainstormGraphTokens | null): TreeTokens | null {
  if (tokens === null) return null
  return { input: tokens.input, output: tokens.output, cacheRead: tokens.cacheRead ?? null, cacheWrite: tokens.cacheWrite ?? null }
}

/** Sum of known values; null when there are none or any is unknown. */
function sumOfKnown(values: readonly (number | null)[]): number | null {
  if (values.length === 0 || values.includes(null)) return null
  return (values as number[]).reduce((sum, value) => sum + value, 0)
}

function sumTokens(all: readonly (TreeTokens | null)[]): TreeTokens | null {
  if (all.length === 0 || all.includes(null)) return null
  const known = all as TreeTokens[]
  return {
    input: known.reduce((sum, tokens) => sum + tokens.input, 0),
    output: known.reduce((sum, tokens) => sum + tokens.output, 0),
    cacheRead: sumOfKnown(known.map((tokens) => tokens.cacheRead)),
    cacheWrite: sumOfKnown(known.map((tokens) => tokens.cacheWrite)),
  }
}

/** Earliest start and latest end of `spans`; endedMs null while any runs; null when none is given. */
function spanOver(spans: readonly (TreeSpan | null)[]): TreeSpan | null {
  const known = spans.filter((span) => span !== null)
  if (known.length === 0) return null
  const startedMs = Math.min(...known.map((span) => span.startedMs))
  const endedTimes = known.map((span) => span.endedMs)
  const isAnyRunning = endedTimes.includes(null)
  return { startedMs, endedMs: isAnyRunning ? null : Math.max(...(endedTimes as number[])) }
}

function treeAgent(node: BrainstormGraphNode): PlanTreeAgent[] {
  if (node.kind !== "agent" || node.agent === undefined) return []
  const { handle, role, tier } = node.agent
  return [{
    handle, role, tier: tierOf(tier), name: UNNAMED_ROLES.has(role) ? "" : node.title,
    status: agentStatus(node.time), span: spanOf(node.time), tokens: treeTokens(node.tokens), cost: node.cost,
  }]
}

/** The nodes of `kind` whose `from` names one of `parents`, graph order, each once. */
function childrenOfKind(parents: readonly BrainstormGraphNode[], kind: string, graph: PlanTreeGraph): BrainstormGraphNode[] {
  const childIds = new Set(parents.flatMap((parent) => graph.childrenById.get(parent.id) ?? []).filter((child) => child.kind === kind).map((child) => child.id))
  return [...graph.nodeById.values()].filter((node) => childIds.has(node.id))
}

function treeTask(task: BrainstormGraphNode, graph: PlanTreeGraph): PlanTreeTask {
  return {
    id: task.id, title: task.title, status: stateStatus(task), commit: task.commit ?? null,
    agents: childrenOfKind([task], "agent", graph).flatMap(treeAgent),
  }
}

/** The status of the wave started last; the last in graph order when none carries time; waiting without waves. */
function latestWaveStatus(waves: readonly BrainstormGraphNode[]): TreeStatus {
  const startedMsOf = (wave: BrainstormGraphNode) => (wave.time === undefined ? -Infinity : Date.parse(wave.time.started))
  const latest = waves.reduce<BrainstormGraphNode | undefined>(
    (latestSoFar, wave) => (latestSoFar === undefined || startedMsOf(wave) >= startedMsOf(latestSoFar) ? wave : latestSoFar), undefined,
  )
  return latest === undefined ? "waiting" : stateStatus(latest)
}

const openPointCount = (points: readonly BrainstormPoint[]) => points.filter((point) => point.state === "open").length

interface BranchHead { id: string; kind: PlanTreeBranch["kind"]; title: string; specification: BrainstormSpecification | null; status: TreeStatus }

function treeBranch(
  head: BranchHead, waves: readonly BrainstormGraphNode[], ownAgentNodes: readonly BrainstormGraphNode[], openPoints: number, graph: PlanTreeGraph,
): PlanTreeBranch {
  const agentNodes = [...ownAgentNodes, ...childrenOfKind(waves, "agent", graph)]
  const taskNodes = childrenOfKind(waves, "task", graph)
  const tasks = taskNodes.map((task) => treeTask(task, graph))
  const taskAgentNodes = childrenOfKind(taskNodes, "agent", graph)
  const timedNodes = [...waves, ...agentNodes, ...taskNodes, ...taskAgentNodes]
  return {
    ...head,
    summary: {
      span: spanOver(timedNodes.map((node) => spanOf(node.time))),
      tasksDone: tasks.filter((task) => task.status === "done").length,
      tasksTotal: tasks.length,
      openPoints,
      tokens: sumTokens(waves.map((wave) => treeTokens(wave.tokens))),
      cost: sumOfKnown(waves.map((wave) => wave.cost)),
    },
    agents: agentNodes.flatMap(treeAgent),
    tasks,
  }
}

/** A plan with branches is blocked when any is, running when any branch or plan agent runs or has finished, else waiting. */
function planStatus(plan: BrainstormGraphNode, branches: readonly PlanTreeBranch[], agents: readonly PlanTreeAgent[]): TreeStatus {
  if (plan.status === "landed") return "done"
  if (plan.status === "cancelled") return "cancelled"
  const statuses = [...branches, ...agents].map((row) => row.status)
  if (statuses.includes("blocked")) return "blocked"
  return statuses.some((status) => status === "running" || status === "done") ? "running" : "waiting"
}

/** A plan card's tree: its specification branches, then its minors waves, with the plan's own agents and figures. */
export function planTree({ plan, specifications, planPoints, points }: PlanTreeSource, graph: PlanTreeGraph): PlanTree {
  const specificationBranches = specifications.map(({ item, node }) => {
    const waves = childrenOfKind([node], "wave", graph)
    const status = node.status === "landed" ? "done" : latestWaveStatus(waves)
    const openPoints = openPointCount(points.filter((point) => (point.from ?? []).includes(item.id)))
    return treeBranch({ id: item.id, kind: "specification", title: item.title ?? "", specification: item, status }, waves, childrenOfKind([node], "agent", graph), openPoints, graph)
  })
  const minorsBranches = childrenOfKind([plan], "wave", graph).map((wave) =>
    treeBranch({ id: wave.id, kind: "minors", title: wave.title, specification: null, status: stateStatus(wave) }, [wave], [], 0, graph))
  const branches = [...specificationBranches, ...minorsBranches]
  const agents = childrenOfKind([plan], "agent", graph).flatMap(treeAgent)
  return {
    status: planStatus(plan, branches, agents),
    summary: {
      span: spanOver([...agents.map((agent) => agent.span), ...branches.map((branch) => branch.summary.span)]),
      tasksDone: branches.reduce((sum, branch) => sum + branch.summary.tasksDone, 0),
      tasksTotal: branches.reduce((sum, branch) => sum + branch.summary.tasksTotal, 0),
      openPoints: openPointCount(planPoints),
      tokens: treeTokens(plan.tokens),
      cost: plan.cost,
    },
    agents,
    branches,
    landing: plan.commit ?? null,
  }
}
