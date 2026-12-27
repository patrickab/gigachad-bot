// A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model).
// - Pure, no React; filled into every plan card by brainstormOverview.ts, rendered by PlanTree.tsx
// - Association only from graph `from` (contract plan-tree-graph); nothing inferred from ids, titles or times
// - Holds no clock time, duration text or pixel offset: the view derives offsets from spans on the plan's axis and now
// - Missing facts never throw: an absent or null `span`, absent cache kinds or `commit` (older factory answer) become null
// - Statuses: an agent's from its `span` alone; a task's and wave's from their state; a branch takes its latest-started wave's
// - Each wave once: the factory's wave `from` names the plan and the specifications it serves, so a wave naming one of the
//   plan's specifications sits only under the first of them (log order); only a wave naming none is a minors branch
// - Each agent once: one whose `from` names waves of several branches (the plan's architect or orchestrator) is the plan's
// - Figures sum the agents' own, each once, never the wave or plan node's: those count a shared agent under every wave
// - An ended plan that is not loaded has its figures from the factory (`settledPlanTree`), the same as the sums over its loaded part
// - Branch order: merged branches by merge time (their waves' latest end), then the others by start time

import { TIERS, type AgentType, type BrainstormSettledPlan, type GraphCommit, type GraphSpan, type Tier } from "agent-factory/answers"
import type {
  BrainstormGraphNode, BrainstormGraphTokens, BrainstormPoint, BrainstormSpecification,
} from "@/lib/domain/brainstorm"

/** running: started, not ended; landing: reviewed or merged right now; waiting: not started; done: ended (merged, done, landed). */
export type TreeStatus = "running" | "landing" | "waiting" | "done" | "cancelled" | "blocked"
/** Epoch milliseconds of a graph `span`; endedMs null while running (the view draws it to now). */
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
  /** null: the node carries no `span`: no bar. */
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
/** The figures of a plan or branch row; tokens and cost sum the agents below, each once. */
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
  /** Agents on the plan record node, or shared by waves of several branches (architect, the plan's orchestrator). */
  agents: PlanTreeAgent[]
  /** Merged branches by merge time, then the others by start time; untimed ones last in their group, log then graph order. */
  branches: PlanTreeBranch[]
  /** The landing commit once the plan landed. */
  landing: GraphCommit | null
}

/** The indexed brainstorm graph; every map in graph order. */
export interface PlanTreeGraph {
  nodeById: ReadonlyMap<string, BrainstormGraphNode>
  /** Each node's place in graph order. */
  positionById: ReadonlyMap<string, number>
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
  /** The points of the brainstorm's log by each record their `from` names. */
  pointsByRecord: ReadonlyMap<string, readonly BrainstormPoint[]>
}

const STATUS_BY_STATE: Record<string, TreeStatus> = {
  merged: "done", done: "done", landed: "done", cancelled: "cancelled", blocked: "blocked", queued: "waiting", pending: "waiting",
  reviewing: "landing", merging: "landing",
}
/** Roles whose live status stays in `state`: their rows carry no name. */
const UNNAMED_ROLES: ReadonlySet<AgentType> = new Set(["orchestrator", "reviewer"])

export const tierOf = (tier: string | null): Tier | null => TIERS.find((known) => known === tier) ?? null

const stateStatus = (node: BrainstormGraphNode): TreeStatus => (node.state === null ? "waiting" : STATUS_BY_STATE[node.state] ?? "running")

function agentStatus(span: GraphSpan | null | undefined): TreeStatus {
  if (!span) return "waiting"
  return span.end === null ? "running" : "done"
}

function spanOf(span: GraphSpan | null | undefined): TreeSpan | null {
  if (!span) return null
  return { startedMs: Date.parse(span.start), endedMs: span.end === null ? null : Date.parse(span.end) }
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
    status: agentStatus(node.span), span: spanOf(node.span), tokens: treeTokens(node.tokens), cost: node.cost,
  }]
}

/** The nodes of `ids` in graph order; never walks the whole graph, which every row of every plan would repeat. */
export function nodesInGraphOrder(ids: ReadonlySet<string>, graph: Pick<PlanTreeGraph, "nodeById" | "positionById">): BrainstormGraphNode[] {
  const positionOf = (node: BrainstormGraphNode) => graph.positionById.get(node.id) ?? 0
  return [...ids].flatMap((id) => graph.nodeById.get(id) ?? []).sort((first, second) => positionOf(first) - positionOf(second))
}

/** The nodes of `kind` whose `from` names one of `parents`, graph order, each once. */
function childrenOfKind(parents: readonly BrainstormGraphNode[], kind: string, graph: PlanTreeGraph): BrainstormGraphNode[] {
  const children = parents.flatMap((parent) => graph.childrenById.get(parent.id) ?? [])
  return nodesInGraphOrder(new Set(children.filter((child) => child.kind === kind).map((child) => child.id)), graph)
}

function treeTask(task: BrainstormGraphNode, graph: PlanTreeGraph): PlanTreeTask {
  return {
    id: task.id, title: task.title, status: stateStatus(task), commit: task.commit ?? null,
    agents: childrenOfKind([task], "agent", graph).flatMap(treeAgent),
  }
}

/** The status of the wave started last; the last in graph order when none carries time; waiting without waves. */
function latestWaveStatus(waves: readonly BrainstormGraphNode[]): TreeStatus {
  const startedMsOf = (wave: BrainstormGraphNode) => (wave.span ? Date.parse(wave.span.start) : -Infinity)
  const latest = waves.reduce<BrainstormGraphNode | undefined>(
    (latestSoFar, wave) => (latestSoFar === undefined || startedMsOf(wave) >= startedMsOf(latestSoFar) ? wave : latestSoFar), undefined,
  )
  return latest === undefined ? "waiting" : stateStatus(latest)
}

const openPointCount = (points: readonly BrainstormPoint[]) => points.filter((point) => point.state === "open").length

interface BranchHead { id: string; kind: PlanTreeBranch["kind"]; title: string; specification: BrainstormSpecification | null; status: TreeStatus }

/** A branch with the times it is ordered by. */
interface PlacedBranch { branch: PlanTreeBranch; mergedMs: number | null; startedMs: number | null }

const agentsBelow = (branch: PlanTreeBranch) => [...branch.agents, ...branch.tasks.flatMap((task) => task.agents)]

/** Token and cost sums of `agents`, each handle once. */
function agentFigures(agents: readonly PlanTreeAgent[]): Pick<PlanTreeSummary, "tokens" | "cost"> {
  const uniqueAgents = [...new Map(agents.map((agent) => [agent.handle, agent])).values()]
  return { tokens: sumTokens(uniqueAgents.map((agent) => agent.tokens)), cost: sumOfKnown(uniqueAgents.map((agent) => agent.cost)) }
}

function treeBranch(
  head: BranchHead, waves: readonly BrainstormGraphNode[], agentNodes: readonly BrainstormGraphNode[], openPoints: number, graph: PlanTreeGraph,
): PlacedBranch {
  const taskNodes = childrenOfKind(waves, "task", graph)
  const tasks = taskNodes.map((task) => treeTask(task, graph))
  const taskAgentNodes = childrenOfKind(taskNodes, "agent", graph)
  const timedNodes = [...waves, ...agentNodes, ...taskNodes, ...taskAgentNodes]
  const agents = agentNodes.flatMap(treeAgent)
  const span = spanOver(timedNodes.map((node) => spanOf(node.span)))
  const branch: PlanTreeBranch = {
    ...head,
    summary: {
      span,
      tasksDone: tasks.filter((task) => task.status === "done").length,
      tasksTotal: tasks.length,
      openPoints,
      ...agentFigures([...agents, ...tasks.flatMap((task) => task.agents)]),
    },
    agents,
    tasks,
  }
  const isMerged = head.status === "done"
  const mergedMs = isMerged ? spanOver(waves.map((wave) => spanOf(wave.span)))?.endedMs ?? null : null
  return { branch, mergedMs, startedMs: span?.startedMs ?? null }
}

/** Merged branches by merge time, then the others by start time; a branch without the time follows the timed ones of its group. */
function inMergeOrder(placed: readonly PlacedBranch[]): PlanTreeBranch[] {
  const byTime = (timeOf: (entry: PlacedBranch) => number | null) => (first: PlacedBranch, second: PlacedBranch) =>
    (timeOf(first) ?? Number.MAX_SAFE_INTEGER) - (timeOf(second) ?? Number.MAX_SAFE_INTEGER)
  const merged = placed.filter((entry) => entry.branch.status === "done").sort(byTime((entry) => entry.mergedMs))
  const unmerged = placed.filter((entry) => entry.branch.status !== "done").sort(byTime((entry) => entry.startedMs))
  return [...merged, ...unmerged].map((entry) => entry.branch)
}

/** The branch each of the plan's waves belongs to: the first specification (log order) its `from` names, else its own minors branch. */
function branchIdByWave(waves: readonly BrainstormGraphNode[], specificationIds: readonly string[]): Map<string, string> {
  return new Map(waves.map((wave) => [wave.id, specificationIds.find((id) => wave.from.includes(id)) ?? wave.id]))
}

/** The branch an agent serving waves belongs to; null when its waves lie in several branches (an agent of the plan). */
function agentBranchId(agent: BrainstormGraphNode, branchIdOfWave: ReadonlyMap<string, string>): string | null {
  const branchIds = new Set(agent.from.flatMap((id) => branchIdOfWave.get(id) ?? []))
  return branchIds.size === 1 ? [...branchIds][0] : null
}

/** A plan with branches is blocked when any is, landing when only reviews and merges are left under way, running when anything else runs or has finished, else waiting. */
function planStatus(plan: BrainstormGraphNode, branches: readonly PlanTreeBranch[], agents: readonly PlanTreeAgent[]): TreeStatus {
  if (plan.status === "landed") return "done"
  if (plan.status === "cancelled") return "cancelled"
  const statuses = [...branches, ...agents].map((row) => row.status)
  if (statuses.includes("blocked")) return "blocked"
  // Agents run in a review too: only the branches tell it from building
  const branchStatuses = branches.map((branch) => branch.status)
  if (branchStatuses.includes("landing") && !branchStatuses.includes("running")) return "landing"
  return statuses.some((status) => status === "running" || status === "done") ? "running" : "waiting"
}

/** The tree of an ended plan that is not loaded: its figures and landing commit, without agents and branches. */
export function settledPlanTree(plan: BrainstormGraphNode, settled: BrainstormSettledPlan): PlanTree {
  const { span, tasksDone, tasksTotal, openPoints, tokens, cost } = settled
  return {
    status: plan.status === "cancelled" ? "cancelled" : "done",
    summary: { span: spanOf(span), tasksDone, tasksTotal, openPoints, tokens: treeTokens(tokens), cost },
    agents: [],
    branches: [],
    landing: plan.commit ?? null,
  }
}

/** A plan card's tree: its specification and minors branches in merge order, with the plan's own agents and figures. */
export function planTree({ plan, specifications, planPoints, pointsByRecord }: PlanTreeSource, graph: PlanTreeGraph): PlanTree {
  const specificationNodes = specifications.map(({ node }) => node)
  const waves = childrenOfKind([plan, ...specificationNodes], "wave", graph)
  const branchIdOfWave = branchIdByWave(waves, specificationNodes.map((node) => node.id))
  const wavesOf = (branchId: string) => waves.filter((wave) => branchIdOfWave.get(wave.id) === branchId)
  const waveAgentNodes = childrenOfKind(waves, "agent", graph)
  const waveAgentsOf = (branchId: string) => waveAgentNodes.filter((agent) => agentBranchId(agent, branchIdOfWave) === branchId)
  const sharedAgentNodes = waveAgentNodes.filter((agent) => agentBranchId(agent, branchIdOfWave) === null)

  const specificationBranches = specifications.map(({ item, node }) => {
    const ownWaves = wavesOf(node.id)
    const status = node.status === "landed" ? "done" : latestWaveStatus(ownWaves)
    const openPoints = openPointCount(pointsByRecord.get(item.id) ?? [])
    const agentNodes = [...childrenOfKind([node], "agent", graph), ...waveAgentsOf(node.id)]
    return treeBranch({ id: item.id, kind: "specification", title: item.title ?? "", specification: item, status }, ownWaves, agentNodes, openPoints, graph)
  })
  const minorsBranches = waves.filter((wave) => branchIdOfWave.get(wave.id) === wave.id).map((wave) =>
    treeBranch({ id: wave.id, kind: "minors", title: wave.title, specification: null, status: stateStatus(wave) }, [wave], waveAgentsOf(wave.id), 0, graph))
  const branches = inMergeOrder([...specificationBranches, ...minorsBranches])
  const agents = [...childrenOfKind([plan], "agent", graph), ...sharedAgentNodes].flatMap(treeAgent)
  return {
    status: planStatus(plan, branches, agents),
    summary: {
      span: spanOver([...agents.map((agent) => agent.span), ...branches.map((branch) => branch.summary.span)]),
      tasksDone: branches.reduce((sum, branch) => sum + branch.summary.tasksDone, 0),
      tasksTotal: branches.reduce((sum, branch) => sum + branch.summary.tasksTotal, 0),
      openPoints: openPointCount(planPoints),
      ...agentFigures([...agents, ...branches.flatMap(agentsBelow)]),
    },
    agents,
    branches,
    landing: plan.commit ?? null,
  }
}
