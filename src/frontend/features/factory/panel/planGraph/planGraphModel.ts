// The plan graph's model: what of the factory's `work` graph (`WorkGraph` of the brainstorm answer) is drawn, and what belongs to a card.
// - Pure, no React and no React Flow: the graph's surface and details only draw what these functions answer
// - Parents, dependencies and states are read from `work` as given, never derived from other parts of the brainstorm
// - A brainstorm holds thousands of nodes: every function indexes once and stays linear in nodes and links
// - A wave may wait for a wave of another plan (contract wave-links). A link is drawn between the innermost visible cards of its two
//   ends, so one into a closed plan ends at the plan's card; a plan's own link is left out where a wave's shows the same more closely
// - `nodeLook` is the one rule for a node's state in words and tone: card, counts and details all name a node by it, never by `state` alone
// - Running work with no agent of its own, whose unfinished parts all wait, reads as what they wait for
// - What needs somebody is an issue: one per cause, never one per node waiting behind it. Every holder of the cause answers it too
// - Whether a draft plan needs the owner is told by his open decisions alone, those of the Decide inbox; without one it is still being planned
// - A plan's architect is an agent of the plan, although the graph lists it at the plan's waves
// - An ended plan of `settledPlans` is not loaded (contract plans-view-slim): `work` may still hold single waves of it that others wait
//   for, so its card stays closed, links into it end there, and its times come from its settled figures
// - An ended node's time spans its agents too, as the factory counts it: loading a plan changes neither its time nor its place
// - A parked plan is drawn only on request and counted nowhere; while hidden it keeps no ended plan in the drawing

import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import { formatCost, formatDuration } from "@/lib/domain/factory"
import type { AgentType, BrainstormSettledPlan, WorkGraph, WorkLink, WorkNode, WorkState } from "agent-factory/answers"
import { agentEntry, type AgentEntry } from "../brainstormOverview"
import type { DecisionItem } from "../decideInbox"

/** `isAwaitingPart`: opened, but drawn closed until its plan is loaded. */
export interface GraphCard { id: string; parent: string | null; node: WorkNode; isOpen: boolean; canOpen: boolean; isAwaitingPart: boolean }
/** Runs from the dependency (`source`) to the card waiting for it (`target`); `parent` is the innermost card that holds both, null for none. */
export interface GraphConnection {
  id: string; source: string; target: string; parent: string | null; fulfilled: boolean; isMoving: boolean
}
/** `endedPlanCount`, `parkedPlanCount`: the plans a switch hides or reveals, the same number in both its positions. */
export interface VisibleGraph { cards: GraphCard[]; connections: GraphConnection[]; endedPlanCount: number; parkedPlanCount: number }
export interface GraphView {
  shownPlanIds: ReadonlySet<string>; openIds: ReadonlySet<string>; areEndedShown: boolean; areParkedShown: boolean
  /** Orders the ended plans, the latest first; without it they keep the order of `work.nodes`. */
  factsById?: ReadonlyMap<string, NodeFacts>
  settledPlans?: SettledPlans
}
/** The ended plans that are not loaded, by id. */
export type SettledPlans = Readonly<Record<string, BrainstormSettledPlan>>
const NO_SETTLED_PLANS: SettledPlans = {}

const ENDED_STATES: ReadonlySet<WorkState> = new Set<WorkState>(["done", "cancelled"])
const NOT_STARTED_STATES: ReadonlySet<WorkState> = new Set<WorkState>(["draft", "parked", "waiting", "ready", "stuck"])

/** The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last. */
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph {
  const childrenByParent = groupBy(work.nodes, (node) => node.parent)
  const shownPlans = (childrenByParent.get(null) ?? []).filter((plan) => view.shownPlanIds.has(plan.id))
  const parkedPlans = shownPlans.filter(isParked)
  const drawablePlans = view.areParkedShown ? shownPlans : shownPlans.filter((plan) => !isParked(plan))
  const foldedPlanIds = foldedEndedPlanIds(drawablePlans)

  const cards: GraphCard[] = []
  const addCard = (node: WorkNode) => {
    const children = childrenByParent.get(node.id) ?? []
    const settled = view.settledPlans?.[node.id]
    const canOpen = settled ? hasWaves(settled) : children.length > 0
    const isOpened = canOpen && view.openIds.has(node.id)
    const isOpen = isOpened && !settled
    cards.push({ id: node.id, parent: node.parent, node, isOpen, canOpen, isAwaitingPart: isOpened && !isOpen })
    if (isOpen) children.forEach(addCard)
  }
  drawablePlans.filter((plan) => !foldedPlanIds.has(plan.id)).forEach(addCard)
  if (view.areEndedShown) {
    const endedAtMs = (plan: WorkNode) => view.factsById?.get(plan.id)?.endedAtMs ?? 0
    drawablePlans.filter((plan) => foldedPlanIds.has(plan.id)).sort((a, b) => endedAtMs(b) - endedAtMs(a)).forEach(addCard)
  }

  return { cards, connections: connectionsBetween(cards, work), endedPlanCount: foldedPlanIds.size, parkedPlanCount: parkedPlans.length }
}

/** Whether a plan that is not loaded has something to open; one whose waves never started and have no tasks counts as empty. */
const hasWaves = ({ tasksTotal, span }: BrainstormSettledPlan): boolean => tasksTotal > 0 || span !== null

export const isParked = (node: WorkNode): boolean => node.state === "parked"

/** The ended plans no shown plan still to start links to directly. */
function foldedEndedPlanIds(shownPlans: readonly WorkNode[]): Set<string> {
  const plansToStart = shownPlans.filter((plan) => NOT_STARTED_STATES.has(plan.state))
  const linkedIds = new Set(plansToStart.flatMap((plan) => plan.after.map((link) => link.id)))
  const foldedPlans = shownPlans.filter((plan) => ENDED_STATES.has(plan.state) && !linkedIds.has(plan.id))
  return new Set(foldedPlans.map((plan) => plan.id))
}

interface Nested { id: string; parent: string | null }

/** The item and all that hold it, the outermost first; empty for an unknown id. */
export function pathTo<Item extends Nested>(id: string | null, itemById: ReadonlyMap<string, Item>): Item[] {
  const path: Item[] = []
  for (let item = itemById.get(id ?? ""); item; item = itemById.get(item.parent ?? "")) path.unshift(item)
  return path
}

/** The plan and those it or its parts are linked to directly, in either direction. */
export function withLinkedPlans(work: WorkGraph, planId: string): string[] {
  const nodeById = new Map(work.nodes.map((node) => [node.id, node]))
  const planIdOf = (id: string) => pathTo(id, nodeById).at(0)?.id
  const linkedPairs = work.nodes.flatMap((node) => node.after.map((link) => [planIdOf(link.id), planIdOf(node.id)]))
  const linkedIds = linkedPairs.filter((pair) => pair.includes(planId)).flat()
  return [...new Set([planId, ...linkedIds.filter((id) => id !== undefined)])]
}

/** The paths to both ends of a connection from where they part: their first items are siblings, held by `parent`. */
export function partingPaths<Item extends Nested>(
  { source, target }: { source: string; target: string }, itemById: ReadonlyMap<string, Item>,
): { parent: string | null; sourcePath: Item[]; targetPath: Item[] } {
  const [sourcePath, targetPath] = [pathTo(source, itemById), pathTo(target, itemById)]
  const isShared = (item: Item, depth: number) => item.id === targetPath[depth]?.id
  const sharedCount = sourcePath.filter(isShared).length
  return {
    parent: sourcePath[sharedCount - 1]?.id ?? null, sourcePath: sourcePath.slice(sharedCount), targetPath: targetPath.slice(sharedCount),
  }
}

const connectionId = (source: string, target: string) => `${source}->${target}`

function connectionsBetween(cards: readonly GraphCard[], work: WorkGraph): GraphConnection[] {
  const nodeById = new Map(work.nodes.map((node) => [node.id, node]))
  const cardById = new Map(cards.map((card) => [card.id, card]))
  const visibleCardOf = (id: string) => pathTo(id, nodeById).findLast((node) => cardById.has(node.id))?.id
  const links = work.nodes.flatMap((node) => node.after.flatMap(({ id, fulfilled }) => {
    const [source, target] = [visibleCardOf(id), visibleCardOf(node.id)]
    if (source === undefined || target === undefined || source === target) return []
    const isBetweenCards = source === id && target === node.id
    return [{ source, target, fulfilled, isMoving: nodeById.get(id)?.state === "running", isBetweenCards }]
  }))

  const linksByConnection = groupBy(links, ({ source, target }) => connectionId(source, target))
  const connections = [...linksByConnection].map(([id, sameEnds]): GraphConnection => {
    const [{ source, target }] = sameEnds
    // The cards' own link tells more of them than the links of what they hide
    const ownLinks = sameEnds.filter(({ isBetweenCards }) => isBetweenCards)
    const shownLinks = ownLinks.length > 0 ? ownLinks : sameEnds
    return {
      id, source, target, parent: partingPaths({ source, target }, cardById).parent,
      fulfilled: shownLinks.every((link) => link.fulfilled), isMoving: shownLinks.some((link) => link.isMoving),
    }
  })
  const repeatedIds = new Set(connections.flatMap((connection) => connectionIdsAround(connection, cardById)))
  const connectionsByTarget = groupBy(connections.filter(({ id }) => !repeatedIds.has(id)), ({ target }) => target)
  return cards.flatMap(({ id }) => connectionsByTarget.get(id) ?? [])
}

/** The ids of the connections that would show the same link between cards holding its ends. */
function connectionIdsAround(connection: GraphConnection, cardById: ReadonlyMap<string, GraphCard>): string[] {
  const { sourcePath, targetPath } = partingPaths(connection, cardById)
  const ids = sourcePath.flatMap((source) => targetPath.map((target) => connectionId(source.id, target.id)))
  return ids.filter((id) => id !== connection.id)
}

export interface GraphChain { cardIds: ReadonlySet<string>; connectionIds: ReadonlySet<string> }

/**
 * What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.
 *
 * - Its connections are only those on a path through the card
 * - A connection between a card's contents and a card outside counts as the card's too: an open plan waits through its waves
 * - Empty for an id without a visible card
 */
export function chainOf(graph: VisibleGraph, id: string): GraphChain {
  const cardById = new Map(graph.cards.map((card) => [card.id, card]))
  if (!cardById.has(id)) return { cardIds: new Set(), connectionIds: new Set() }

  const ends = graph.connections.map((connection) => ({ connection, ...partingPaths(connection, cardById) }))
  const entering = groupBy(ends.flatMap(({ connection, targetPath }) => targetPath.map((card) => ({ card, connection }))), ({ card }) => card.id)
  const leaving = groupBy(ends.flatMap(({ connection, sourcePath }) => sourcePath.map((card) => ({ card, connection }))), ({ card }) => card.id)
  const connectionsInto = (cardId: string) => (entering.get(cardId) ?? []).map(({ connection }) => connection)
  const connectionsFrom = (cardId: string) => (leaving.get(cardId) ?? []).map(({ connection }) => connection)
  const dependencyIds = reachableFrom(id, (cardId) => connectionsInto(cardId).map(({ source }) => source))
  const dependentIds = reachableFrom(id, (cardId) => connectionsFrom(cardId).map(({ target }) => target))
  const connectionsOnPath = [...[...dependencyIds].flatMap(connectionsInto), ...[...dependentIds].flatMap(connectionsFrom)]

  const linkedIds = new Set([...dependencyIds, ...dependentIds])
  const cardIds = new Set(linkedIds)
  // A parent precedes its children, so one pass reaches contents at any depth
  for (const card of graph.cards) {
    if (card.parent !== null && cardIds.has(card.parent)) cardIds.add(card.id)
  }
  for (const linkedId of linkedIds) pathTo(linkedId, cardById).forEach((holder) => cardIds.add(holder.id))
  return { cardIds, connectionIds: new Set(connectionsOnPath.map((connection) => connection.id)) }
}

/** `otherPlan`: the plan that holds `node`, null when it is the asked node's own or `node` is a plan itself. */
export interface GraphRelation { node: WorkNode; otherPlan: WorkNode | null; reason: string | null; fulfilled: boolean }

/** A node's direct links in both directions, over the whole `work`, also plans not shown. */
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] } {
  const nodeById = new Map(work.nodes.map((node) => [node.id, node]))
  const planOf = (nodeId: string) => pathTo(nodeId, nodeById).at(0)
  const relation = (node: WorkNode, { reason, fulfilled }: WorkLink): GraphRelation => {
    const plan = planOf(node.id)
    const isInOtherPlan = plan !== undefined && plan !== node && plan !== planOf(id)
    return { node, otherPlan: isInOtherPlan ? plan : null, reason, fulfilled }
  }
  const waitsFor = (nodeById.get(id)?.after ?? []).flatMap((link) => {
    const node = nodeById.get(link.id)
    return node ? [relation(node, link)] : []
  })
  const neededBy = work.nodes.flatMap((node) => node.after.filter((link) => link.id === id).map((link) => relation(node, link)))
  return { waitsFor, neededBy }
}

/** `owner`: the owner has to decide. `blocked`: does not go on by itself, first the affair of its wave's orchestrator. */
export type StateTone = "done" | "running" | "review" | "merging" | "waiting" | "owner" | "blocked" | "quiet"
export interface StateLook { label: string; tone: StateTone }

const STATE_LOOKS: Record<WorkState, StateLook> = {
  draft: { label: "Being planned", tone: "waiting" },
  parked: { label: "Parked", tone: "quiet" },
  waiting: { label: "Waits, then starts", tone: "waiting" },
  ready: { label: "Starts next", tone: "waiting" },
  running: { label: "Running", tone: "running" },
  done: { label: "Finished", tone: "done" },
  cancelled: { label: "Cancelled", tone: "quiet" },
  stuck: { label: "Blocked", tone: "blocked" },
}
const isKnownState = (state: string): state is WorkState => Object.hasOwn(STATE_LOOKS, state)

/** A state's words and tone; a newer factory's unknown state is shown as its own text. */
export function stateLook(state: string): StateLook {
  return isKnownState(state) ? STATE_LOOKS[state] : { label: state, tone: "quiet" }
}

/** What a wave does now, by its stage; a stage without an entry is told by the node's state alone. */
const WAVE_PHASES: Readonly<Record<string, StateLook>> = {
  orchestrating: { label: "Planning", tone: "running" },
  building: { label: "Building", tone: "running" },
  reviewing: { label: "In review", tone: "review" },
  merging: { label: "Merging", tone: "merging" },
}
const phaseLook = (phase: string | null | undefined): StateLook | undefined =>
  Object.values(WAVE_PHASES).find(({ label }) => label === phase)

/** What a node's `waitingFor` reads as. */
const WAIT_LABELS: Record<NonNullable<WorkNode["waitingFor"]>, string> = {
  proof: "Waits for gate proof", cores: "Waits for cores", "pi-slot": "Waits for work folder",
}
const isKnownWait = (waitingFor: string): waitingFor is keyof typeof WAIT_LABELS => Object.hasOwn(WAIT_LABELS, waitingFor)

/** An agent of a node; times in ms since the epoch. */
export interface WorkAgent extends AgentEntry {
  startedAtMs: number
  /** null while it works. */
  endedAtMs: number | null
}
/** `decision`: waits for the owner. `blocked`: stuck, and itself the cause. */
export interface NodeIssue { node: WorkNode; kind: "decision" | "blocked" }

/** What is known of a node beside `work`; times in ms since the epoch, null while unknown. */
export interface NodeFacts {
  /** What a running wave does now. */
  phase: string | null
  /** Agents at work on it or below it. */
  agentCount: number
  /** Agents at work on it or below it by role; an agent whose role the graph leaves out is missing here, not in `agentCount`. */
  activeRoles: ReadonlyMap<AgentType, number>
  /** The node's own agents, those at work first, then the latest first; none of the nodes below it. */
  agents: readonly WorkAgent[]
  /** Its direct parts that run now, in the order of `work.nodes`. */
  runningParts: readonly WorkNode[]
  /** For running work that only waits: the part, or a part's part, whose wait it reads as. */
  waitingPart?: WorkNode
  /** What holds it or something below it, decisions first; at most one per node and kind. */
  issues: readonly NodeIssue[]
  /** The owner's open decisions on this node itself; none of the nodes below it. */
  decisions: readonly DecisionItem[]
  startedAtMs: number | null
  /** null while it runs. */
  endedAtMs: number | null
  /** Dollars. */
  cost: number | null
  /** How much of it is done, 0 to 1: a plan counts the tasks of its running waves too, so one long wave shows progress. */
  doneShare: number | null
}

const NO_DECISIONS: ReadonlyMap<string, readonly DecisionItem[]> = new Map()

/** The facts of every node of `work`; the figures of a node missing in the graph are unknown. */
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
  settledPlans: SettledPlans = NO_SETTLED_PLANS,
): ReadonlyMap<string, NodeFacts> {
  const nodeById = new Map(work.nodes.map((node) => [node.id, node]))
  const graphNodeById = new Map(graphNodes.map((node) => [node.id, node]))
  const agentNodesByHolder = groupBy(graphNodes.filter((node) => node.kind === "agent"), (node) => agentHolderId(node, nodeById))
  const childrenByParent = groupBy(work.nodes, (node) => node.parent)
  const factsById = new Map<string, NodeFacts>()

  const addFacts = (node: WorkNode): NodeFacts => {
    const children = (childrenByParent.get(node.id) ?? []).map((child) => ({ node: child, facts: addFacts(child) }))
    const graphNode = graphNodeById.get(node.id)
    const agentNodes = agentNodesByHolder.get(node.id) ?? []
    const activeAgentNodes = agentNodes.filter(({ span }) => span?.end === null)
    const decisions = decisionsByNodeId.get(node.id) ?? []
    const isEnded = ENDED_STATES.has(node.state)
    const issues = isEnded ? [] : [...ownIssues(node, decisions, nodeById), ...children.flatMap((child) => child.facts.issues)]
    const settled = settledPlans[node.id]
    const spans = [settled?.span, graphNode?.span, ...(isEnded ? agentNodes.map(({ span }) => span) : [])]
    const starts = [...spans.map((span) => timeOf(span?.start)), ...children.map(({ facts }) => facts.startedAtMs)].filter((time) => time !== null)
    const ends = [...spans.map((span) => timeOf(span?.end)), ...children.map(({ facts }) => facts.endedAtMs)].filter((time) => time !== null)
    const facts: NodeFacts = {
      phase: node.state === "running" ? WAVE_PHASES[graphNode?.state ?? ""]?.label ?? null : null,
      agentCount: children.reduce((count, child) => count + child.facts.agentCount, activeAgentNodes.length),
      activeRoles: sumOfRoles([rolesOf(activeAgentNodes), ...children.map((child) => child.facts.activeRoles)]),
      agents: workAgents(agentNodes),
      runningParts: children.flatMap((child) => child.node.state === "running" ? [child.node] : []),
      issues: [...issues.filter(({ kind }) => kind === "decision"), ...issues.filter(({ kind }) => kind === "blocked")],
      decisions,
      startedAtMs: starts.length > 0 ? Math.min(...starts) : null,
      endedAtMs: isEnded && ends.length > 0 ? Math.max(...ends) : null,
      cost: graphNode?.cost ?? null,
      doneShare: settled ? partsDoneShare(node) : doneShareOf(node, children.map((child) => child.node.state === "done" ? 1 : child.facts.doneShare ?? 0)),
    }
    const isAtWorkItself = activeAgentNodes.length > 0
    if (node.state === "running" && !isAtWorkItself) facts.waitingPart = waitingPartOf(children)
    factsById.set(node.id, facts)
    return facts
  }
  childrenByParent.get(null)?.forEach(addFacts)
  return factsById
}

/** The waiting part that speaks for its holder, one with a `waitingFor` first; none unless all unfinished parts wait. */
function waitingPartOf(children: readonly { node: WorkNode; facts: NodeFacts }[]): WorkNode | undefined {
  const unfinished = children.filter(({ node }) => !ENDED_STATES.has(node.state))
  const waitingParts = unfinished.flatMap(({ node, facts }) => node.state === "waiting" ? [node] : facts.waitingPart ?? [])
  if (waitingParts.length < unfinished.length) return undefined
  return waitingParts.find((part) => part.waitingFor) ?? waitingParts[0]
}

const timeOf = (iso: string | null | undefined): number | null => iso ? Date.parse(iso) : null

/** The node an agent works for: the first it lists, so that no agent counts twice; for an architect that wave's plan. */
function agentHolderId({ agent, from }: BrainstormGraphNode, nodeById: ReadonlyMap<string, WorkNode>): string | undefined {
  const firstNode = nodeById.get(from[0])
  const isPlanAgentAtWave = agent?.role === "architect" && firstNode?.kind === "wave"
  return isPlanAgentAtWave ? firstNode.parent ?? undefined : from[0]
}

function workAgents(agentNodes: readonly BrainstormGraphNode[]): WorkAgent[] {
  const agents = agentNodes.flatMap((node) => {
    const { span } = node
    if (!span) return []
    return agentEntry(node).map((entry) => ({ ...entry, startedAtMs: Date.parse(span.start), endedAtMs: timeOf(span.end) }))
  })
  const isEnded = (agent: WorkAgent) => agent.endedAtMs !== null
  return agents.sort((a, b) => Number(isEnded(a)) - Number(isEnded(b)) || b.startedAtMs - a.startedAtMs)
}

function rolesOf(agentNodes: readonly BrainstormGraphNode[]): Map<AgentType, number> {
  const nodesByRole = groupBy(agentNodes.flatMap(({ agent }) => agent ? [agent] : []), ({ role }) => role)
  return new Map([...nodesByRole].map(([role, agents]) => [role, agents.length]))
}

function sumOfRoles(roleCounts: readonly ReadonlyMap<AgentType, number>[]): Map<AgentType, number> {
  const sum = new Map<AgentType, number>()
  for (const [role, count] of roleCounts.flatMap((counts) => [...counts])) sum.set(role, (sum.get(role) ?? 0) + count)
  return sum
}

function ownIssues(node: WorkNode, decisions: readonly DecisionItem[], nodeById: ReadonlyMap<string, WorkNode>): NodeIssue[] {
  return [
    ...(decisions.length > 0 ? [{ node, kind: "decision" as const }] : []),
    ...(isCauseOfBlock(node, nodeById) ? [{ node, kind: "blocked" as const }] : []),
  ]
}

/** Whether a node is stuck for another reason than a stuck node it waits for; a cancelled one is such a reason. */
function isCauseOfBlock(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): boolean {
  if (node.state !== "stuck") return false
  const awaitedStates = node.after.filter((link) => !link.fulfilled).map((link) => nodeById.get(link.id)?.state)
  return awaitedStates.includes("cancelled") || !awaitedStates.includes("stuck")
}

const partsDoneShare = ({ progress }: WorkNode): number | null =>
  progress && progress.total > 0 ? progress.done / progress.total : null

function doneShareOf(node: WorkNode, childShares: readonly number[]): number | null {
  if (!node.progress || node.progress.total === 0) return null
  if (node.kind !== "plan") return partsDoneShare(node)
  // A plan may have specifications without a wave yet, and waves without a specification
  const partCount = Math.max(node.progress.total, childShares.length)
  return childShares.reduce((sum, share) => sum + share, 0) / partCount
}

/** Agents at work, time taken and cost, as far as known; `nowMs` null for an ended node, whose time is unknown without its end. */
export function figuresOf(facts: NodeFacts | undefined, nowMs: number | null): string[] {
  if (!facts) return []
  const { agentCount, startedAtMs, cost } = facts
  const lastMs = facts.endedAtMs ?? nowMs
  return [
    agentCount > 0 && `${agentCount} ${agentCount === 1 ? "agent" : "agents"}`,
    startedAtMs !== null && lastMs !== null && formatDuration(lastMs - startedAtMs),
    cost !== null && formatCost(cost),
  ].filter((figure) => figure !== false)
}

/** The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`. */
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string {
  if (kind === "plan") return title
  const change = title.replace(/^[^\s:]+\/[^\s:]+: /, "").replace(/^[a-z]+(\([^)]*\))?!?: /, "")
  return capitalized(change)
}

export const capitalized = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1)

/** What a waiting node waits for, in a few words, a parked plan first; null without an open link. */
export function waitLabel(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): string | null {
  const open = node.after.flatMap((link) => link.fulfilled ? [] : [nodeById.get(link.id)]).filter((source) => source !== undefined)
  if (node.state !== "waiting" || open.length === 0) return null
  const parked = open.find(isParked)
  const awaited = parked ? `parked ${shortTitle(parked)}` : shortTitle(open[0])
  return `After ${awaited}${open.length > 1 ? ` +${open.length - 1}` : ""}`
}

/** What a card says of its node, in finished words: two equal summaries look the same. */
export interface CardSummary {
  /** The state; for running work its phase, where known. */
  label: string
  tone: StateTone
  /** What holds it or something below it, where the state does not say so itself. */
  issueTone: "owner" | "blocked" | null
  /** The issue, else what runs in it or what it waits for. */
  detail: string | null
  progress: string | null
  /** 0 to 1; null for work that is not on its way. */
  doneShare: number | null
  /** Agents, time and cost. */
  figures: string
}

const ISSUE_TONES = { decision: "owner", blocked: "blocked" } as const

export function cardSummary(
  node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>, nodeById: ReadonlyMap<string, WorkNode>, nowMs: number,
): CardSummary {
  const facts = factsById.get(node.id)
  const { label, tone } = nodeLook(node, factsById)
  const waitingNode = isStuckBehindAnother(node, facts) ? { ...node, state: "waiting" as const } : node
  const isEnded = ENDED_STATES.has(node.state)
  const issueTone = facts?.issues.length ? ISSUE_TONES[facts.issues[0].kind] : null
  return {
    label,
    tone,
    issueTone: issueTone === tone ? null : issueTone,
    detail: issueLabel(node, facts) ?? runningLabel(node, facts) ?? waitLabel(waitingNode, nodeById)
      ?? unnamedWaitReason(facts?.waitingPart ?? node) ?? (node.state === "stuck" ? node.why : null),
    progress: progressLabel(node, facts),
    doneShare: isEnded ? null : facts?.doneShare ?? null,
    figures: figuresOf(facts, isEnded ? null : nowMs).join(" · "),
  }
}

/** A draft plan the owner has to decide on: approve it, or first answer what is asked about it. */
function undecidedDraftLook(decisions: readonly DecisionItem[]): StateLook {
  const isApprovalDue = decisions.some(({ kind }) => kind === "planApproval")
  return { label: isApprovalDue ? "Needs your approval" : "Needs your decision", tone: "owner" }
}

/**
 * A node's state in words and tone.
 *
 * - Running work reads by its phase, where known, and as waiting while all it has left waits
 * - A node stuck only behind another blocked one waits
 * - A draft plan needs the owner only while a decision of his is open on it
 */
export function nodeLook(node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): StateLook {
  const facts = factsById.get(node.id)
  if (node.state === "draft" && facts?.decisions.length) return undecidedDraftLook(facts.decisions)
  if (node.state === "waiting") return waitingLook(node)
  if (facts?.waitingPart) return waitingLook(facts.waitingPart, "Waiting")
  const { label, tone } = stateLook(isStuckBehindAnother(node, facts) ? "waiting" : node.state)
  const runningParts = node.state === "running" ? facts?.runningParts ?? [] : []
  const partPhase = runningParts.length === 1 ? factsById.get(runningParts[0].id)?.phase : null
  return phaseLook(facts?.phase ?? partPhase) ?? { label, tone }
}

/** `fallbackLabel` names a wait without a known `waitingFor`. */
function waitingLook({ waitingFor }: WorkNode, fallbackLabel = STATE_LOOKS.waiting.label): StateLook {
  const label = waitingFor && isKnownWait(waitingFor) ? WAIT_LABELS[waitingFor] : fallbackLabel
  return { label, tone: "waiting" }
}

/** The factory's sentence for a `waitingFor` of a newer factory, which has no words here. */
const unnamedWaitReason = ({ waitingFor, why }: WorkNode): string | null => waitingFor && !isKnownWait(waitingFor) ? why : null

/** Stuck, but the cause is another blocked node, which alone counts as blocked; false without `facts`, which tell the cause. */
const isStuckBehindAnother = (node: WorkNode, facts: NodeFacts | undefined): boolean =>
  node.state === "stuck" && facts !== undefined && !facts.issues.some(({ kind }) => kind === "blocked")

/** The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other node. */
export function blockersOf(work: WorkGraph, node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): WorkNode[] {
  const isHeldUp = (held: WorkNode) => isStuckBehindAnother(held, factsById.get(held.id))
  if (!isHeldUp(node)) return []
  const nodeById = new Map(work.nodes.map((each) => [each.id, each]))
  const stuckNodesBefore = (id: string) => (nodeById.get(id)?.after ?? [])
    .filter((link) => !link.fulfilled && nodeById.get(link.id)?.state === "stuck")
    .map((link) => link.id)
  const stuckNodes = [...reachableFrom(node.id, stuckNodesBefore)].flatMap((id) => nodeById.get(id) ?? [])
  return stuckNodes.filter((stuckNode) => !isHeldUp(stuckNode))
}

/** The most pressing issue; null also where the node's own state says it all. */
function issueLabel(node: WorkNode, facts: NodeFacts | undefined): string | null {
  if (!facts || facts.issues.length === 0) return null
  const [issue] = facts.issues
  const more = facts.issues.length > 1 ? ` +${facts.issues.length - 1}` : ""
  const prefix = issue.kind === "decision" ? "Needs you" : "Blocked"
  if (issue.node.id !== node.id) return `${prefix}: ${shortTitle(issue.node)}${more}`
  if (issue.kind === "blocked") return node.why
  const question = facts.decisions.find(({ kind }) => kind !== "planApproval")
  return question ? `${prefix}: ${question.title}${more}` : null
}

/** The parts at work, for a node without such parts its agents by role. */
function runningLabel(node: WorkNode, facts: NodeFacts | undefined): string | null {
  if (!facts || node.state !== "running" || facts.waitingPart) return null
  const { runningParts, activeRoles } = facts
  if (runningParts.length > 0) return `${shortTitle(runningParts[0])}${runningParts.length > 1 ? ` +${runningParts.length - 1}` : ""}`
  return roleLabels(activeRoles).join(", ") || null
}

/** `2 coders`, `1 reviewer`. */
export const roleLabels = (activeRoles: NodeFacts["activeRoles"]): string[] =>
  [...activeRoles].map(([role, count]) => `${count} ${role}${count === 1 ? "" : "s"}`)

/** How much of a running plan is built, e.g. `96%`: its specifications count only once whole waves are done. null for any other node. */
export function builtLabel({ kind, state }: WorkNode, facts: NodeFacts | undefined): string | null {
  if (kind !== "plan" || state !== "running" || facts?.doneShare == null) return null
  return `${Math.floor(facts.doneShare * 100)}%`
}

function progressLabel(node: WorkNode, facts: NodeFacts | undefined): string | null {
  const { progress } = node
  const partsLabel = progress && progress.total > 0 ? `${progress.done}/${progress.total}` : null
  return builtLabel(node, facts) ?? partsLabel
}

export interface PlanCount { tone: StateTone; label: string; planIds: string[] }

const COUNTED_TONES: readonly { tone: StateTone; label: string; pluralLabel?: string }[] = [
  { tone: "owner", label: "needs you", pluralLabel: "need you" }, { tone: "blocked", label: "blocked" },
  { tone: "running", label: "running" }, { tone: "review", label: "in review" }, { tone: "merging", label: "merging" },
  { tone: "waiting", label: "waiting" },
]

const NO_FACTS: ReadonlyMap<string, NodeFacts> = new Map()

/** The group a plan counts in: its most pressing issue, which comes first, else its state. */
function countedTone(plan: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): StateTone {
  const issue = factsById.get(plan.id)?.issues.at(0)
  return issue ? ISSUE_TONES[issue.kind] : nodeLook(plan, factsById).tone
}

/** The shown plans that have neither ended nor are parked, each counted once by what it needs, the owner's first; an empty group is left out. */
export function planCounts(work: WorkGraph, shownPlanIds: ReadonlySet<string>, factsById = NO_FACTS): PlanCount[] {
  const plans = work.nodes.filter((node) => node.kind === "plan" && shownPlanIds.has(node.id) && !isParked(node))
  const plansByTone = groupBy(plans, (plan) => countedTone(plan, factsById))
  return COUNTED_TONES
    .map(({ tone, label, pluralLabel = label }) => {
      const planIds = (plansByTone.get(tone) ?? []).map((plan) => plan.id)
      return { tone, label: planIds.length === 1 ? label : pluralLabel, planIds }
    })
    .filter(({ planIds }) => planIds.length > 0)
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
export function reachableFrom(startId: string, nextIds: (id: string) => string[]): Set<string> {
  const reachedIds = new Set([startId])
  // A Set iterates over ids added while iterating
  for (const id of reachedIds) nextIds(id).forEach((nextId) => reachedIds.add(nextId))
  return reachedIds
}
