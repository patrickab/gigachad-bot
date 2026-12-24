// The plan graph's model: what of the factory's `work` graph (lib/domain/workGraph.ts) is drawn, and what belongs to a card.
// - Pure, no React and no React Flow: the graph's surface and details only draw what these functions answer
// - Parents, dependencies and states are read from `work` as given, never derived from other parts of the brainstorm
// - A brainstorm holds thousands of nodes: every function indexes once and stays linear in nodes and links

import type { WorkGraph, WorkLink, WorkNode, WorkState } from "@/lib/domain/workGraph"

export interface GraphCard { id: string; parent: string | null; node: WorkNode; isOpen: boolean; canOpen: boolean }
/** Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both. */
export interface GraphConnection {
  id: string; source: string; target: string; parent: string | null; fulfilled: boolean; isMoving: boolean
}
/** `endedPlanCount`: the plans the ended switch hides or reveals, the same number in both positions. */
export interface VisibleGraph { cards: GraphCard[]; connections: GraphConnection[]; endedPlanCount: number }
export interface GraphView { shownPlanIds: ReadonlySet<string>; openIds: ReadonlySet<string>; areEndedShown: boolean }

const ENDED_STATES: ReadonlySet<WorkState> = new Set<WorkState>(["done", "cancelled"])
const NOT_STARTED_STATES: ReadonlySet<WorkState> = new Set<WorkState>(["draft", "waiting", "ready", "stuck"])

/** The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`. */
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
  shownPlans.filter((plan) => view.areEndedShown || !foldedPlanIds.has(plan.id)).forEach(addCard)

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
