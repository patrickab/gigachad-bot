// Builds a plan card's tree from the brainstorm graph: its branches, tasks and agents with their statuses, times and figures.
// Its statuses of plans, specifications, waves and tasks are also what the overview's dots show.
// Figures count each agent once; a wave serving several specifications sits under the first.

import { TIERS, type AgentType, type BrainstormSettledPlan, type GraphCommit, type GraphSpan, type GraphTokens, type Tier } from "agent-factory/answers"
import type {
  BrainstormGraphNode, BrainstormPoint, BrainstormSpecification,
} from "@/lib/domain/brainstorm"

export type TreeStatus = "running" | "landing" | "waiting" | "done" | "cancelled" | "blocked"
/** `endedMs` is null while running. */
export interface TreeSpan { startedMs: number; endedMs: number | null }
/** `input` is the uncached input. */
export type TreeTokens = GraphTokens

export interface PlanTreeAgent {
  handle: string
  role: AgentType
  tier: Tier | null
  name: string
  status: TreeStatus
  span: TreeSpan | null
  tokens: TreeTokens | null
  /** Dollars. */
  cost: number | null
}
export interface PlanTreeTask {
  id: string
  title: string
  status: TreeStatus
  commit: GraphCommit | null
  agents: PlanTreeAgent[]
}
export interface PlanTreeSummary {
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
  title: string
  specification: BrainstormSpecification | null
  status: TreeStatus
  summary: PlanTreeSummary
  agents: PlanTreeAgent[]
  tasks: PlanTreeTask[]
}
export interface PlanTree {
  status: TreeStatus
  summary: PlanTreeSummary
  /** The plan's own and those shared by waves of several branches. */
  agents: PlanTreeAgent[]
  branches: PlanTreeBranch[]
  landing: GraphCommit | null
}

export interface PlanTreeGraph {
  nodeById: ReadonlyMap<string, BrainstormGraphNode>
  positionById: ReadonlyMap<string, number>
  /** The nodes whose `from` names the key. */
  childrenById: ReadonlyMap<string, readonly BrainstormGraphNode[]>
}
export interface PlanTreeSource {
  plan: BrainstormGraphNode
  specifications: readonly { item: BrainstormSpecification; node: BrainstormGraphNode }[]
  planPoints: readonly BrainstormPoint[]
  pointsByRecord: ReadonlyMap<string, readonly BrainstormPoint[]>
}

const STATUS_BY_STATE: Record<string, TreeStatus> = {
  merged: "done", done: "done", landed: "done", cancelled: "cancelled", blocked: "blocked", queued: "waiting", pending: "waiting",
  reviewing: "landing", merging: "landing",
}
// Their node's title holds a live status, not a name
const UNNAMED_ROLES: ReadonlySet<AgentType> = new Set(["orchestrator", "reviewer"])

export const tierOf = (tier: string | null): Tier | null => TIERS.find((known) => known === tier) ?? null

/** A wave's or task's status from its factory state. */
export const workStatus = (state: string | null): TreeStatus => (state === null ? "waiting" : STATUS_BY_STATE[state] ?? "running")

function agentStatus(span: GraphSpan | null | undefined): TreeStatus {
  if (!span) return "waiting"
  return span.end === null ? "running" : "done"
}

function spanOf(span: GraphSpan | null | undefined): TreeSpan | null {
  if (!span) return null
  return { startedMs: Date.parse(span.start), endedMs: span.end === null ? null : Date.parse(span.end) }
}

/** null when there are no values or any is unknown. */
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
    cacheRead: known.reduce((sum, tokens) => sum + tokens.cacheRead, 0),
    cacheWrite: known.reduce((sum, tokens) => sum + tokens.cacheWrite, 0),
  }
}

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
    status: agentStatus(node.span), span: spanOf(node.span), tokens: node.tokens, cost: node.cost,
  }]
}

// Never walks the whole graph: every row of every plan would repeat that
function nodesInGraphOrder(ids: ReadonlySet<string>, graph: PlanTreeGraph): BrainstormGraphNode[] {
  const positionOf = (node: BrainstormGraphNode) => graph.positionById.get(node.id) ?? 0
  return [...ids].flatMap((id) => graph.nodeById.get(id) ?? []).sort((first, second) => positionOf(first) - positionOf(second))
}

export function childrenOfKind(parents: readonly BrainstormGraphNode[], kind: string, graph: PlanTreeGraph): BrainstormGraphNode[] {
  const children = parents.flatMap((parent) => graph.childrenById.get(parent.id) ?? [])
  return nodesInGraphOrder(new Set(children.filter((child) => child.kind === kind).map((child) => child.id)), graph)
}

function treeTask(task: BrainstormGraphNode, graph: PlanTreeGraph): PlanTreeTask {
  return {
    id: task.id, title: task.title, status: workStatus(task.state), commit: task.commit ?? null,
    agents: childrenOfKind([task], "agent", graph).flatMap(treeAgent),
  }
}

/** A specification takes the first of these that one of its waves has: unfinished ones by severity, then finished ones. */
const WAVE_STATUS_PRECEDENCE: readonly TreeStatus[] = ["blocked", "running", "landing", "waiting", "done", "cancelled"]

/** Counts every wave that names the specification, also one the tree shows under another branch. */
export function specificationStatus(specification: BrainstormGraphNode, graph: PlanTreeGraph): TreeStatus {
  if (specification.status === "landed") return "done"
  const waveStatuses = new Set(childrenOfKind([specification], "wave", graph).map((wave) => workStatus(wave.state)))
  return WAVE_STATUS_PRECEDENCE.find((status) => waveStatuses.has(status)) ?? "waiting"
}

const openPointCount = (points: readonly BrainstormPoint[]) => points.filter((point) => point.state === "open").length

interface BranchHead { id: string; kind: PlanTreeBranch["kind"]; title: string; specification: BrainstormSpecification | null; status: TreeStatus }

interface PlacedBranch { branch: PlanTreeBranch; mergedMs: number | null; startedMs: number | null }

const agentsBelow = (branch: PlanTreeBranch) => [...branch.agents, ...branch.tasks.flatMap((task) => task.agents)]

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

function inMergeOrder(placed: readonly PlacedBranch[]): PlanTreeBranch[] {
  const byTime = (timeOf: (entry: PlacedBranch) => number | null) => (first: PlacedBranch, second: PlacedBranch) =>
    (timeOf(first) ?? Number.MAX_SAFE_INTEGER) - (timeOf(second) ?? Number.MAX_SAFE_INTEGER)
  const merged = placed.filter((entry) => entry.branch.status === "done").sort(byTime((entry) => entry.mergedMs))
  const unmerged = placed.filter((entry) => entry.branch.status !== "done").sort(byTime((entry) => entry.startedMs))
  return [...merged, ...unmerged].map((entry) => entry.branch)
}

function branchIdByWave(waves: readonly BrainstormGraphNode[], specificationIds: readonly string[]): Map<string, string> {
  return new Map(waves.map((wave) => [wave.id, specificationIds.find((id) => wave.from.includes(id)) ?? wave.id]))
}

/** null when the agent's waves lie in several branches. */
function agentBranchId(agent: BrainstormGraphNode, branchIdOfWave: ReadonlyMap<string, string>): string | null {
  const branchIds = new Set(agent.from.flatMap((id) => branchIdOfWave.get(id) ?? []))
  return branchIds.size === 1 ? [...branchIds][0] : null
}

interface PlanWork {
  waves: BrainstormGraphNode[]
  /** The specification a wave is shown under, else the wave's own id. */
  branchIdOfWave: ReadonlyMap<string, string>
  /** Those that name no specification of the plan. */
  minorsWaves: BrainstormGraphNode[]
  waveAgentNodes: BrainstormGraphNode[]
  /** The plan's own agents and those shared by waves of several branches. */
  planAgentNodes: BrainstormGraphNode[]
}

function planWork(plan: BrainstormGraphNode, specifications: readonly BrainstormGraphNode[], graph: PlanTreeGraph): PlanWork {
  const waves = childrenOfKind([plan, ...specifications], "wave", graph)
  const branchIdOfWave = branchIdByWave(waves, specifications.map((node) => node.id))
  const waveAgentNodes = childrenOfKind(waves, "agent", graph)
  const sharedAgentNodes = waveAgentNodes.filter((agent) => agentBranchId(agent, branchIdOfWave) === null)
  return {
    waves, branchIdOfWave, waveAgentNodes,
    minorsWaves: waves.filter((wave) => branchIdOfWave.get(wave.id) === wave.id),
    planAgentNodes: [...childrenOfKind([plan], "agent", graph), ...sharedAgentNodes],
  }
}

/** The status of a plan's tree, without building the tree. */
export function planStatus(plan: BrainstormGraphNode, specifications: readonly BrainstormGraphNode[], graph: PlanTreeGraph): TreeStatus {
  if (plan.status === "landed") return "done"
  if (plan.status === "cancelled") return "cancelled"
  const { minorsWaves, planAgentNodes } = planWork(plan, specifications, graph)
  const workStatuses = [
    ...specifications.map((node) => specificationStatus(node, graph)), ...minorsWaves.map((wave) => workStatus(wave.state)),
  ]
  if (workStatuses.includes("blocked")) return "blocked"
  // Agents run in a review too: only specifications and waves tell it from building
  if (workStatuses.includes("landing") && !workStatuses.includes("running")) return "landing"
  const agentStatuses = planAgentNodes.flatMap(treeAgent).map((agent) => agent.status)
  const hasBegun = [...workStatuses, ...agentStatuses].some((status) => status === "running" || status === "done")
  return hasBegun ? "running" : "waiting"
}

/** The tree of an ended plan that is not loaded. */
export function settledPlanTree(plan: BrainstormGraphNode, settled: BrainstormSettledPlan): PlanTree {
  const { span, tasksDone, tasksTotal, openPoints, tokens, cost } = settled
  return {
    status: plan.status === "cancelled" ? "cancelled" : "done",
    summary: { span: spanOf(span), tasksDone, tasksTotal, openPoints, tokens, cost },
    agents: [],
    branches: [],
    landing: plan.commit ?? null,
  }
}

export function planTree({ plan, specifications, planPoints, pointsByRecord }: PlanTreeSource, graph: PlanTreeGraph): PlanTree {
  const specificationNodes = specifications.map(({ node }) => node)
  const { waves, branchIdOfWave, minorsWaves, waveAgentNodes, planAgentNodes } = planWork(plan, specificationNodes, graph)
  const wavesOf = (branchId: string) => waves.filter((wave) => branchIdOfWave.get(wave.id) === branchId)
  const waveAgentsOf = (branchId: string) => waveAgentNodes.filter((agent) => agentBranchId(agent, branchIdOfWave) === branchId)

  const specificationBranches = specifications.map(({ item, node }) => {
    const ownWaves = wavesOf(node.id)
    const status = specificationStatus(node, graph)
    const openPoints = openPointCount(pointsByRecord.get(item.id) ?? [])
    const agentNodes = [...childrenOfKind([node], "agent", graph), ...waveAgentsOf(node.id)]
    return treeBranch({ id: item.id, kind: "specification", title: item.title ?? "", specification: item, status }, ownWaves, agentNodes, openPoints, graph)
  })
  const minorsBranches = minorsWaves.map((wave) =>
    treeBranch({ id: wave.id, kind: "minors", title: wave.title, specification: null, status: workStatus(wave.state) }, [wave], waveAgentsOf(wave.id), 0, graph))
  const branches = inMergeOrder([...specificationBranches, ...minorsBranches])
  const agents = planAgentNodes.flatMap(treeAgent)
  return {
    status: planStatus(plan, specificationNodes, graph),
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
