// What the brainstorm graph says of the state of a plan, a goal (its `specification`), a wave and a task.
import { TIERS, type Tier } from "agent-factory/answers"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { StateLook } from "./planGraph/planGraphModel"

export type WorkStatus = "running" | "landing" | "waiting" | "done" | "cancelled" | "blocked"

export const LOOK_BY_STATUS: Record<WorkStatus, StateLook> = {
  done: { label: "Finished", tone: "done" },
  waiting: { label: "Not started", tone: "waiting" },
  cancelled: { label: "Cancelled", tone: "quiet" },
  running: { label: "Running", tone: "running" },
  landing: { label: "In review or merging", tone: "review" },
  blocked: { label: "Blocked", tone: "blocked" },
}

export interface StatusGraph {
  nodeById: ReadonlyMap<string, BrainstormGraphNode>
  positionById: ReadonlyMap<string, number>
  /** The nodes whose `from` names the key. */
  childrenById: ReadonlyMap<string, readonly BrainstormGraphNode[]>
}

const STATUS_BY_STATE: Record<string, WorkStatus> = {
  merged: "done", done: "done", landed: "done", cancelled: "cancelled", blocked: "blocked", queued: "waiting", pending: "waiting",
  reviewing: "landing", merging: "landing",
}

export const tierOf = (tier: string | null): Tier | null => TIERS.find((known) => known === tier) ?? null

/** A wave's or task's status from its factory state. */
export const workStatus = (state: string | null): WorkStatus => (state === null ? "waiting" : STATUS_BY_STATE[state] ?? "running")

// Never walks the whole graph: every row of every plan would repeat that
function nodesInGraphOrder(ids: ReadonlySet<string>, graph: StatusGraph): BrainstormGraphNode[] {
  const positionOf = (node: BrainstormGraphNode) => graph.positionById.get(node.id) ?? 0
  return [...ids].flatMap((id) => graph.nodeById.get(id) ?? []).sort((first, second) => positionOf(first) - positionOf(second))
}

export function childrenOfKind(parents: readonly BrainstormGraphNode[], kind: string, graph: StatusGraph): BrainstormGraphNode[] {
  const children = parents.flatMap((parent) => graph.childrenById.get(parent.id) ?? [])
  return nodesInGraphOrder(new Set(children.filter((child) => child.kind === kind).map((child) => child.id)), graph)
}

/** A specification takes the first of these that one of its waves has: unfinished ones by severity, then finished ones. */
const WAVE_STATUS_PRECEDENCE: readonly WorkStatus[] = ["blocked", "running", "landing", "waiting", "done", "cancelled"]

export function specificationStatus(specification: BrainstormGraphNode, graph: StatusGraph): WorkStatus {
  if (specification.status === "landed") return "done"
  const waveStatuses = new Set(childrenOfKind([specification], "wave", graph).map((wave) => workStatus(wave.state)))
  return WAVE_STATUS_PRECEDENCE.find((status) => waveStatuses.has(status)) ?? "waiting"
}

export function planStatus(plan: BrainstormGraphNode, specifications: readonly BrainstormGraphNode[], graph: StatusGraph): WorkStatus {
  if (plan.status === "landed") return "done"
  if (plan.status === "cancelled") return "cancelled"
  const workStatuses = [
    ...specifications.map((node) => specificationStatus(node, graph)),
    ...childrenOfKind([plan, ...specifications], "wave", graph).map((wave) => workStatus(wave.state)),
  ]
  if (workStatuses.includes("blocked")) return "blocked"
  // Agents run in a review too: only specifications and waves tell it from building
  if (workStatuses.includes("landing") && !workStatuses.includes("running")) return "landing"
  const hasAgent = childrenOfKind([plan], "agent", graph).some((agent) => agent.span)
  const hasBegun = hasAgent || workStatuses.some((status) => status === "running" || status === "done")
  return hasBegun ? "running" : "waiting"
}
