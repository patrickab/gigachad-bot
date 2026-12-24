// The plan graph's model: what of the factory's `work` graph (`WorkGraph` of the brainstorm answer) is drawn, and what belongs to a card.
// - Pure, no React and no React Flow: the graph's surface and details only draw what these functions answer
// - Parents, dependencies and states are read from `work` as given, never derived from other parts of the brainstorm
// - A brainstorm holds thousands of nodes: every function indexes once and stays linear in nodes and links

import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import { formatCost } from "@/lib/domain/factory"
import type { WorkGraph, WorkLink, WorkNode, WorkState } from "agent-factory/answers"

export interface GraphCard { id: string; parent: string | null; node: WorkNode; isOpen: boolean; canOpen: boolean }
/** Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both. */
export interface GraphConnection {
  id: string; source: string; target: string; parent: string | null; fulfilled: boolean; isMoving: boolean
}
/** `endedPlanCount`: the plans the ended switch hides or reveals, the same number in both positions. */
export interface VisibleGraph { cards: GraphCard[]; connections: GraphConnection[]; endedPlanCount: number }
export interface GraphView {
  shownPlanIds: ReadonlySet<string>; openIds: ReadonlySet<string>; areEndedShown: boolean
  /** Orders the ended plans, the latest first; without it they keep the order of `work.nodes`. */
  factsById?: ReadonlyMap<string, NodeFacts>
}

const ENDED_STATES: ReadonlySet<WorkState> = new Set<WorkState>(["done", "cancelled"])
const NOT_STARTED_STATES: ReadonlySet<WorkState> = new Set<WorkState>(["draft", "waiting", "ready", "stuck"])

/** The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last. */
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph {
  const childrenByParent = groupBy(work.nodes, (node) => node.parent)
  const shownPlans = (childrenByParent.get(null) ?? []).filter((plan) => view.shownPlanIds.has(plan.id))
  const foldedPlanIds = foldedEndedPlanIds(shownPlans)

  const cards: GraphCard[] = []
  const addCard = (node: WorkNode) => {
    const children = childrenByParent.get(node.id) ?? []
    const canOpen = children.length > 0
    const isOpen = canOpen && view.openIds.has(node.id)
    cards.push({ id: node.id, parent: node.parent, node, isOpen, canOpen })
    if (isOpen) children.forEach(addCard)
  }
  shownPlans.filter((plan) => !foldedPlanIds.has(plan.id)).forEach(addCard)
  if (view.areEndedShown) {
    const endedAtMs = (plan: WorkNode) => view.factsById?.get(plan.id)?.endedAtMs ?? 0
    shownPlans.filter((plan) => foldedPlanIds.has(plan.id)).sort((a, b) => endedAtMs(b) - endedAtMs(a)).forEach(addCard)
  }

  return { cards, connections: connectionsBetween(cards), endedPlanCount: foldedPlanIds.size }
}

/** The ended plans no shown plan still to start links to directly. */
function foldedEndedPlanIds(shownPlans: readonly WorkNode[]): Set<string> {
  const plansToStart = shownPlans.filter((plan) => NOT_STARTED_STATES.has(plan.state))
  const linkedIds = new Set(plansToStart.flatMap((plan) => plan.after.map((link) => link.id)))
  const foldedPlans = shownPlans.filter((plan) => ENDED_STATES.has(plan.state) && !linkedIds.has(plan.id))
  return new Set(foldedPlans.map((plan) => plan.id))
}

function connectionsBetween(cards: readonly GraphCard[]): GraphConnection[] {
  const nodeById = new Map(cards.map((card) => [card.id, card.node]))
  return cards.flatMap(({ node: target }) => target.after.flatMap((link) => {
    const source = nodeById.get(link.id)
    if (!source) return []
    return [{
      id: `${source.id}->${target.id}`, source: source.id, target: target.id, parent: target.parent,
      fulfilled: link.fulfilled, isMoving: source.state === "running",
    }]
  }))
}

export interface GraphChain { cardIds: ReadonlySet<string>; connectionIds: ReadonlySet<string> }

/**
 * What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.
 *
 * Its connections are only those on a path through the card. Empty for an id without a visible card.
 */
export function chainOf(graph: VisibleGraph, id: string): GraphChain {
  const cardById = new Map(graph.cards.map((card) => [card.id, card]))
  if (!cardById.has(id)) return { cardIds: new Set(), connectionIds: new Set() }

  const connectionsByTarget = groupBy(graph.connections, (connection) => connection.target)
  const connectionsBySource = groupBy(graph.connections, (connection) => connection.source)
  const dependencyIds = reachableFrom(id, (cardId) => (connectionsByTarget.get(cardId) ?? []).map(({ source }) => source))
  const dependentIds = reachableFrom(id, (cardId) => (connectionsBySource.get(cardId) ?? []).map(({ target }) => target))
  const connectionsOnPath = graph.connections.filter(({ source, target }) => dependencyIds.has(target) || dependentIds.has(source))

  const cardIds = new Set([...dependencyIds, ...dependentIds])
  // A parent precedes its children, so one pass reaches contents at any depth
  for (const card of graph.cards) {
    if (card.parent !== null && cardIds.has(card.parent)) cardIds.add(card.id)
  }
  // Every linked card is a sibling of `id`: its holders are the holders of all
  for (let holderId = cardById.get(id)?.parent; holderId; holderId = cardById.get(holderId)?.parent) cardIds.add(holderId)
  return { cardIds, connectionIds: new Set(connectionsOnPath.map((connection) => connection.id)) }
}

export interface GraphRelation { node: WorkNode; reason: string | null; fulfilled: boolean }

/** A node's direct links in both directions, over the whole `work`, also plans not shown. */
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] } {
  const nodeById = new Map(work.nodes.map((node) => [node.id, node]))
  const waitsFor = (nodeById.get(id)?.after ?? []).flatMap((link) => {
    const node = nodeById.get(link.id)
    return node ? [relation(node, link)] : []
  })
  const neededBy = work.nodes.flatMap((node) => node.after.filter((link) => link.id === id).map((link) => relation(node, link)))
  return { waitsFor, neededBy }
}

const relation = (node: WorkNode, { reason, fulfilled }: WorkLink): GraphRelation => ({ node, reason, fulfilled })

/** `owner`: does not go on without the owner. */
export type StateTone = "done" | "running" | "waiting" | "owner" | "quiet"
export interface StateLook { label: string; tone: StateTone }

const STATE_LOOKS: Record<WorkState, StateLook> = {
  draft: { label: "Needs your approval", tone: "owner" },
  waiting: { label: "Waits, then starts", tone: "waiting" },
  ready: { label: "Starts next", tone: "waiting" },
  running: { label: "Running", tone: "running" },
  done: { label: "Finished", tone: "done" },
  cancelled: { label: "Cancelled", tone: "quiet" },
  stuck: { label: "Needs you", tone: "owner" },
}
const isKnownState = (state: string): state is WorkState => Object.hasOwn(STATE_LOOKS, state)

/** A state's words and tone; a newer factory's unknown state is shown as its own text. */
export function stateLook(state: string): StateLook {
  return isKnownState(state) ? STATE_LOOKS[state] : { label: state, tone: "quiet" }
}

/** What a wave does now, by its stage; a stage without an entry is told by the node's state alone. */
const WAVE_PHASES: Readonly<Record<string, string>> = {
  orchestrating: "Planning", building: "Building", reviewing: "In review", merging: "Merging",
}

/** A node's figures from the brainstorm's graph; times in ms since the epoch, null while unknown. */
export interface NodeFacts {
  /** What a running wave does now. */
  phase: string | null
  /** Agents at work on it or below it. */
  agentCount: number
  startedAtMs: number | null
  /** null while it runs. */
  endedAtMs: number | null
  /** Dollars. */
  cost: number | null
  /** How much of it is done, 0 to 1: a plan counts the tasks of its running waves too, so one long wave shows progress. */
  doneShare: number | null
}

/** The facts of every node of `work`; a node missing in the graph has none. */
export function nodeFacts(work: WorkGraph, graphNodes: readonly BrainstormGraphNode[]): ReadonlyMap<string, NodeFacts> {
  const graphNodeById = new Map(graphNodes.map((node) => [node.id, node]))
  const agentCountById = new Map<string, number>()
  for (const node of graphNodes) {
    if (node.kind !== "agent" || !node.span || node.span.end !== null) continue
    // A plan's architect lists every wave of the plan: only the first counts it, so the plan counts it once
    const holderId = node.from[0]
    if (holderId !== undefined) agentCountById.set(holderId, (agentCountById.get(holderId) ?? 0) + 1)
  }
  const childrenByParent = groupBy(work.nodes, (node) => node.parent)
  const factsById = new Map<string, NodeFacts>()

  const addFacts = (node: WorkNode): NodeFacts => {
    const children = (childrenByParent.get(node.id) ?? []).map((child) => ({ node: child, facts: addFacts(child) }))
    const graphNode = graphNodeById.get(node.id)
    const isEnded = ENDED_STATES.has(node.state)
    const starts = [timeOf(graphNode?.span?.start), ...children.map(({ facts }) => facts.startedAtMs)].filter((time) => time !== null)
    const ends = [timeOf(graphNode?.span?.end), ...children.map(({ facts }) => facts.endedAtMs)].filter((time) => time !== null)
    const facts: NodeFacts = {
      phase: node.state === "running" ? WAVE_PHASES[graphNode?.state ?? ""] ?? null : null,
      agentCount: children.reduce((count, child) => count + child.facts.agentCount, agentCountById.get(node.id) ?? 0),
      startedAtMs: starts.length > 0 ? Math.min(...starts) : null,
      endedAtMs: isEnded && ends.length > 0 ? Math.max(...ends) : null,
      cost: graphNode?.cost ?? null,
      doneShare: doneShareOf(node, children.map((child) => child.node.state === "done" ? 1 : child.facts.doneShare ?? 0)),
    }
    factsById.set(node.id, facts)
    return facts
  }
  childrenByParent.get(null)?.forEach(addFacts)
  return factsById
}

const timeOf = (iso: string | null | undefined): number | null => iso ? Date.parse(iso) : null

function doneShareOf(node: WorkNode, childShares: readonly number[]): number | null {
  if (!node.progress || node.progress.total === 0) return null
  if (node.kind !== "plan") return node.progress.done / node.progress.total
  // A plan may have specifications without a wave yet, and waves without a specification
  const partCount = Math.max(node.progress.total, childShares.length)
  return childShares.reduce((sum, share) => sum + share, 0) / partCount
}

/** `45m`, `1h05m`: whole minutes, for figures that are not refreshed every second. */
export function minutesLabel(ms: number): string {
  const totalMinutes = Math.floor(ms / 60_000)
  if (totalMinutes < 1) return "<1m"
  const hours = Math.floor(totalMinutes / 60)
  return hours === 0 ? `${totalMinutes}m` : `${hours}h${String(totalMinutes % 60).padStart(2, "0")}m`
}

/** Agents at work, time taken and cost, as far as known. */
export function figuresOf(facts: NodeFacts | undefined, nowMs: number): string[] {
  if (!facts) return []
  const { agentCount, startedAtMs, endedAtMs, cost } = facts
  return [
    agentCount > 0 && `${agentCount} ${agentCount === 1 ? "agent" : "agents"}`,
    startedAtMs !== null && minutesLabel((endedAtMs ?? nowMs) - startedAtMs),
    cost !== null && formatCost(cost),
  ].filter((figure) => figure !== false)
}

/** The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`. */
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string {
  if (kind === "plan") return title
  const change = title.replace(/^[^\s:]+\/[^\s:]+: /, "").replace(/^[a-z]+(\([^)]*\))?!?: /, "")
  return change.charAt(0).toUpperCase() + change.slice(1)
}

/** What a waiting node waits for, in a few words; null without an open link. */
export function waitLabel(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): string | null {
  const open = node.after.flatMap((link) => link.fulfilled ? [] : [nodeById.get(link.id)]).filter((source) => source !== undefined)
  if (node.state !== "waiting" || open.length === 0) return null
  return `After ${shortTitle(open[0])}${open.length > 1 ? ` +${open.length - 1}` : ""}`
}

export interface PlanCount { tone: StateTone; label: string; planIds: string[] }

const COUNTED_TONES: readonly { tone: StateTone; label: string; pluralLabel?: string }[] = [
  { tone: "owner", label: "needs you", pluralLabel: "need you" }, { tone: "running", label: "running" }, { tone: "waiting", label: "waiting" },
]

/** The shown plans that have not ended, counted by what they need, the owner's first; an empty group is left out. */
export function planCounts(work: WorkGraph, shownPlanIds: ReadonlySet<string>): PlanCount[] {
  const plans = work.nodes.filter((node) => node.kind === "plan" && shownPlanIds.has(node.id))
  return COUNTED_TONES
    .map(({ tone, label, pluralLabel = label }) => {
      const planIds = plans.filter((plan) => stateLook(plan.state).tone === tone).map((plan) => plan.id)
      return { tone, label: planIds.length === 1 ? label : pluralLabel, planIds }
    })
    .filter(({ planIds }) => planIds.length > 0)
}

/** The plans `planId` may still link to without closing a loop. */
export function linkCandidates(work: WorkGraph, planId: string): WorkNode[] {
  const plans = work.nodes.filter((node) => node.kind === "plan")
  const linkedIds = new Set(plans.find((plan) => plan.id === planId)?.after.map((link) => link.id))
  const links = plans.flatMap((plan) => plan.after.map((link) => ({ dependencyId: link.id, dependentId: plan.id })))
  const linksByDependency = groupBy(links, (link) => link.dependencyId)
  const selfAndDependentIds = reachableFrom(planId, (id) => (linksByDependency.get(id) ?? []).map((link) => link.dependentId))
  return plans.filter((plan) => plan.state !== "cancelled" && !linkedIds.has(plan.id) && !selfAndDependentIds.has(plan.id))
}

/** A plan's `after` lines (contract plan-links): `<id>` or `<id>: <reason>`. */
export function linkLines(links: readonly Pick<WorkLink, "id" | "reason">[]): string[] {
  return links.map(({ id, reason }) => {
    const reasonLine = (reason ?? "").replace(/\s+/g, " ").trim()
    return reasonLine ? `${id}: ${reasonLine}` : id
  })
}

function groupBy<Value, Key>(values: readonly Value[], keyOf: (value: Value) => Key): Map<Key, Value[]> {
  const groups = new Map<Key, Value[]>()
  for (const value of values) {
    const key = keyOf(value)
    const group = groups.get(key)
    if (group) group.push(value)
    else groups.set(key, [value])
  }
  return groups
}

/** `startId` and every id reached from it over `nextIds`. */
function reachableFrom(startId: string, nextIds: (id: string) => string[]): Set<string> {
  const reachedIds = new Set([startId])
  // A Set iterates over ids added while iterating
  for (const id of reachedIds) nextIds(id).forEach((nextId) => reachedIds.add(nextId))
  return reachedIds
}
