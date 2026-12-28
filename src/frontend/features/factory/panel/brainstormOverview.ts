// The Brainstorm tab's flat model (contract brainstorm-overview): every idea and plan once, as a card in one of the sections
// Needs you, Building, Ideas, Landed, Parked, with its questions, decisions, points, specifications, tasks, status dots and a plan's chain.
// Consumes only the narrowed `Brainstorm` answer of lib/domain/brainstorm.ts (logs + the package's graph, its tokens' cache kinds optional); pure, no React.
// - Indexes the graph once per call; a record reaches its cards by walking `from` upward through questions, decisions and specifications
// - Every question line carries the ideas in its reach (`ideaIds`): what the Brainstorm tab's answer field records its decision from
// - A plan's chain walks `from` upward through ideas too, however long; each record once, filed under its nearest chain idea
// - A card or line needs both its log item and its graph node; an unknown node kind or a dangling id is skipped, never thrown on
// - A specification line carries its wave nodes (graph order) with their stage, dot and the task nodes whose `from` names the wave
// - A cancelled plan (graph status "cancelled") is parked whatever waits on it: grey dot, its specifications' stage "cancelled"
// - A plan the owner parked (parked "yes") is parked like a parked idea; Park and Unpark are offered for a plan only where its
//   node of `work` names them (contract plan-graph-work-state)
// - A card's agents, chain and tree and a task line's agents are built when first read: most cards of a long brainstorm stay closed
// - An item's record fields may be absent (items older than the field): no factory plans, priority the factory's default 0, empty title
// - An ended plan of `settledPlans` is not loaded (contract plans-view-slim): its card has its section, dot, cost and the tree's figures as
//   when loaded, but no waves, agents, points and feedback; `isLoaded` tells it from a plan without any
// - Agent nodes become agent rows (contract agent-window) with the graph's values unchanged: a task line carries its own agents; a card
//   every agent below it, graph order: a plan's below it and its specifications through waves and tasks, an idea's below its fast-lane tasks
// - Every plan card carries its tree (contract plan-tree-model, built by planTree.ts): its agents, waves and tasks grouped by
//   specification branch and minors wave from graph `from`, with statuses, spans, summaries and commits; a plan not started has empty branches
import {
  type AgentType, type BrainstormRecordName, type GraphNodeKind, type Tier, type WorkAction, type WorkGraph,
} from "agent-factory/answers"
import {
  type Brainstorm, type BrainstormDecision, type BrainstormGraphNode, type BrainstormGraphTokens, type BrainstormIdea, type BrainstormItem, type BrainstormPlan,
  type BrainstormPoint, type BrainstormQuestion, type BrainstormSpecification,
} from "@/lib/domain/brainstorm"
import { waveStageLabel, type FactoryWaveStage } from "@/lib/domain/factory"
import { nodesInGraphOrder, planTree, settledPlanTree, tierOf, type PlanTree } from "./planTree"

export const OVERVIEW_SECTIONS = ["needsYou", "building", "ideas", "landed", "parked"] as const
export type OverviewSectionKey = (typeof OVERVIEW_SECTIONS)[number]
/** title: "Needs you" | "Building" | "Ideas" | "Landed" | "Parked"; isOpenAtFirst false for landed and parked only. */
export interface OverviewSection { key: OverviewSectionKey; title: string; isOpenAtFirst: boolean; cards: OverviewCard[] }

/** done green, notYet grey, working blue, landing yellow (in review or merging), blocked danger; needsYou bright ink, set only on cards of the needsYou section. */
export type OverviewDot = "done" | "notYet" | "working" | "landing" | "blocked" | "needsYou"

/**
 * answers: the decisions whose `from` names the question directly; empty = open question.
 * ideaIds: ids of the idea records in the question's reach, log order; what an answer's decision comes from beside the question.
 */
export interface QuestionLine { question: BrainstormQuestion; answers: BrainstormDecision[]; ideaIds: string[] }
/** A card another card refers to (idea <-> plan); `id` is the referred card's id. */
export interface CardReference { id: string; title: string; dot: OverviewDot }
/** An agent node as its row shows it (contract agent-window); `handle` opens its window. tier null also for a tier the frontend does not know. */
export interface AgentEntry {
  handle: string; role: AgentType; name: string; tier: Tier | null; tokens: BrainstormGraphTokens | null; cost: number | null
}
/** A fast-lane task an idea led to, or a task of a specification's wave; agents: its own, graph order. */
export interface TaskLine { id: string; title: string; dot: OverviewDot; agents: AgentEntry[] }
/** A wave of a specification: its stage and its tasks, graph order. */
export interface WaveLine { id: string; title: string; dot: OverviewDot; stage: string; tasks: TaskLine[] }
/**
 * repo: directory name (last path segment) of `specification.repo`, or of the brainstorm's repo when empty
 * stage: one word for its waves' stage, "" when none applies or the plan is not loaded
 * detailStore: the plan store whose `plans.get` shows this specification's work; null while the plan has not started
 * waves: the specification's wave nodes, graph order; [] when none
 */
export interface SpecificationLine {
  specification: BrainstormSpecification; repo: string; dot: OverviewDot; stage: string; detailStore: string | null
  waves: WaveLine[]
}

/**
 * One idea of a plan's chain with the chain records filed under it; idea null for the records reaching no chain idea.
 * specifications: chain specifications of another plan (the plan's own are its lines).
 */
export interface ChainGroup {
  idea: BrainstormIdea | null
  questions: QuestionLine[]
  decisions: BrainstormDecision[]
  specifications: BrainstormSpecification[]
}

interface CardBase {
  /** The idea's or plan's record id. */
  id: string
  /** Idea title, plan plan_name. */
  title: string
  dot: OverviewDot
  /** Their answers are empty. */
  openQuestions: QuestionLine[]
  answeredQuestions: QuestionLine[]
  /** Every agent below the card, graph order: a plan's through its waves and tasks, an idea's through its fast-lane tasks. */
  agents: AgentEntry[]
}
export type ParkAction = Extract<WorkAction, "park" | "unpark">

export interface IdeaCard extends CardBase {
  kind: "idea"
  idea: BrainstormIdea
  /** Owner-authored decisions reaching the idea that answer none of its questions. */
  decisions: BrainstormDecision[]
  /** Plans whose ideas include this idea. */
  plans: CardReference[]
  tasks: TaskLine[]
}
export interface PlanCard extends CardBase {
  kind: "plan"
  plan: BrainstormPlan
  /** False for an ended plan whose waves, agents, points and feedback the answer left out: `tree.summary` still holds its figures. */
  isLoaded: boolean
  /** approved === "yes". */
  isApproved: boolean
  /** parked === "yes". */
  isParked: boolean
  /** What the plan's node of `work` offers; null for neither. */
  parkAction: ParkAction | null
  /** factory_plans non-empty. */
  hasStarted: boolean
  /** Every wave of its factory plans cancelled, none landed: set aside, no live work. */
  isCancelled: boolean
  ideas: CardReference[]
  /** The bundle the plan went into the factory with: its upward ideas, questions, decisions and specifications. */
  chain: ChainGroup[]
  /** Specification items with this plan_name, log order. */
  specifications: SpecificationLine[]
  /** Specifications whose graph status is landed. */
  landedCount: number
  /** Open first, then the rest, log order within. */
  points: BrainstormPoint[]
  /** Decisions reaching the plan by a non-owner author. */
  factoryDecisions: BrainstormDecision[]
  feedback: BrainstormItem<"feedback">[]
  /** The plan node's `cost` (sum of its agents), dollars; null: unknown. */
  cost: number | null
  tree: PlanTree
}
export type OverviewCard = IdeaCard | PlanCard

/** Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. */
export const isOwnedBy = (card: OverviewCard, ownerIds: ReadonlySet<string>): boolean =>
  ((card.kind === "idea" ? card.idea : card.plan).sessions ?? []).some((session) => ownerIds.has(session))

const SECTION_TITLES: Record<OverviewSectionKey, string> = {
  needsYou: "Needs you", building: "Building", ideas: "Ideas", landed: "Landed", parked: "Parked",
}
const CLOSED_AT_FIRST: ReadonlySet<OverviewSectionKey> = new Set(["landed", "parked"])

/** The section `key` without cards, for a list that adds cards of its own to it. */
export const emptySection = (key: OverviewSectionKey): OverviewSection =>
  ({ key, title: SECTION_TITLES[key], isOpenAtFirst: !CLOSED_AT_FIRST.has(key), cards: [] })

/** Who writes as the owner: the owner through the views and the supervisor; every other author is a factory role. */
const OWNER_AUTHORS: ReadonlySet<string> = new Set(["user", "supervisor"])
/** The kinds a reach walks through; it stops at an idea or plan and at every other kind. */
const PASS_THROUGH_KINDS: ReadonlySet<GraphNodeKind> = new Set(["question", "decision", "specification"])
/** The kinds a chain walk collects and walks through: ideas too, so a parent idea's chain is followed. */
const CHAIN_KINDS: ReadonlySet<GraphNodeKind> = new Set(["idea", "question", "decision", "specification"])

const WAVE_DOTS: Record<string, OverviewDot> = { merged: "done", reviewing: "landing", merging: "landing", blocked: "blocked", queued: "notYet", cancelled: "notYet" }
const TASK_DOTS: Record<string, OverviewDot> = { done: "done", reviewing: "landing", merging: "landing", blocked: "blocked", pending: "notYet", cancelled: "notYet" }
/** The kinds an agent walk passes through below a card: an agent hangs under a plan's records, a wave or a task. */
const AGENT_PARENT_KINDS: ReadonlySet<GraphNodeKind> = new Set(["wave", "task"])

/** Live dots from least to most severe: the worst one wins. */
const DOT_SEVERITY: readonly OverviewDot[] = ["notYet", "landing", "working", "blocked"]

interface GraphIndex {
  nodeById: Map<string, BrainstormGraphNode>
  positionById: Map<string, number>
  childrenById: Map<string, BrainstormGraphNode[]>
}
interface RecordEntry<R extends BrainstormRecordName> { item: BrainstormItem<R>; node: BrainstormGraphNode }

/** What reaches one idea or plan card, each in log order. */
interface Attachments {
  questions: QuestionLine[]
  decisions: BrainstormDecision[]
  points: BrainstormPoint[]
  feedback: BrainstormItem<"feedback">[]
  tasks: BrainstormGraphNode[]
}

interface QuestionSplit { openQuestions: QuestionLine[]; answeredQuestions: QuestionLine[] }

/** Everything a card needs that does not depend on another card's dot. */
interface Draft<R extends "idea" | "plan"> extends QuestionSplit {
  entry: RecordEntry<R>
  attachments: Attachments
  section: OverviewSectionKey
}

function indexGraph(nodes: readonly BrainstormGraphNode[]): GraphIndex {
  const nodeById = new Map(nodes.map((node) => [node.id, node]))
  const childrenById = new Map<string, BrainstormGraphNode[]>()
  for (const node of nodes) {
    for (const parentId of node.from) {
      const siblings = childrenById.get(parentId)
      if (siblings === undefined) childrenById.set(parentId, [node])
      else siblings.push(node)
    }
  }
  const positionById = new Map([...nodeById.keys()].map((id, position) => [id, position]))
  return { nodeById, positionById, childrenById }
}

/** A log's items that have a graph node of their kind, in log order. */
function recordEntries<R extends BrainstormRecordName>(brainstorm: Brainstorm, kind: R, index: GraphIndex): RecordEntry<R>[] {
  const items: readonly BrainstormItem<R>[] = brainstorm.logs[kind].items
  return items.flatMap((item) => {
    const node = index.nodeById.get(item.id)
    return node?.kind === kind ? [{ item, node }] : []
  })
}

/** The idea and plan ids found walking `from` upward from `node`, passing only through questions, decisions and specifications. */
function reachOf(node: BrainstormGraphNode, index: GraphIndex): Set<string> {
  const reach = new Set<string>()
  const visited = new Set([node.id])
  const pending = [...node.from]
  for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
    const parent = index.nodeById.get(id)
    if (visited.has(id) || parent === undefined) continue
    visited.add(id)
    if (parent.kind === "idea" || parent.kind === "plan") reach.add(id)
    else if (PASS_THROUGH_KINDS.has(parent.kind)) pending.push(...parent.from)
  }
  return reach
}

/** Builds a question entry's line: its answers and the ideas in its reach, log order. */
type QuestionLineOf = (entry: RecordEntry<"question">) => QuestionLine

const emptyAttachments = (): Attachments => ({ questions: [], decisions: [], points: [], feedback: [], tasks: [] })

const isFastLaneTask = (node: BrainstormGraphNode, index: GraphIndex) =>
  node.kind === "task" && !node.from.some((id) => index.nodeById.get(id)?.kind === "wave")

/** What reaches each card id of `cardIds`, in log order (graph order for tasks). */
function collectAttachments(
  brainstorm: Brainstorm, index: GraphIndex, cardIds: Iterable<string>, questionLineOf: QuestionLineOf,
): Map<string, Attachments> {
  const attachmentsById = new Map([...cardIds].map((id) => [id, emptyAttachments()]))
  const attach = (node: BrainstormGraphNode, add: (attachments: Attachments) => void) => {
    for (const id of reachOf(node, index)) {
      const attachments = attachmentsById.get(id)
      if (attachments !== undefined) add(attachments)
    }
  }
  for (const entry of recordEntries(brainstorm, "question", index)) {
    const line = questionLineOf(entry)
    attach(entry.node, (into) => into.questions.push(line))
  }
  for (const { item, node } of recordEntries(brainstorm, "decision", index)) attach(node, (into) => into.decisions.push(item))
  for (const { item, node } of recordEntries(brainstorm, "point", index)) attach(node, (into) => into.points.push(item))
  for (const { item, node } of recordEntries(brainstorm, "feedback", index)) attach(node, (into) => into.feedback.push(item))
  for (const node of brainstorm.graph.nodes) {
    if (isFastLaneTask(node, index)) attach(node, (into) => into.tasks.push(node))
  }
  return attachmentsById
}

/** The decisions by every id their `from` names directly. */
function decisionsByParent(decisions: readonly RecordEntry<"decision">[]): Map<string, BrainstormDecision[]> {
  const byParent = new Map<string, BrainstormDecision[]>()
  for (const { item, node } of decisions) {
    for (const parentId of node.from) byParent.set(parentId, [...(byParent.get(parentId) ?? []), item])
  }
  return byParent
}

function splitQuestions(lines: readonly QuestionLine[]): QuestionSplit {
  return {
    openQuestions: lines.filter((line) => line.answers.length === 0),
    answeredQuestions: lines.filter((line) => line.answers.length > 0),
  }
}

/** A plan's factory plan stores; none when the item predates the field. */
const factoryPlansOf = (plan: BrainstormPlan): readonly string[] => plan.factory_plans ?? []
const hasStarted = (plan: BrainstormPlan) => factoryPlansOf(plan).length > 0
const isPlanLoaded = (planId: string, { settledPlans }: Brainstorm) => settledPlans?.[planId] === undefined

function ideaSection({ item, node }: RecordEntry<"idea">, questions: QuestionSplit): OverviewSectionKey {
  if (item.parked === "yes") return "parked"
  if (questions.openQuestions.length > 0) return "needsYou"
  return node.status === "landed" ? "landed" : "ideas"
}

const CANCELLED = "cancelled"
const isCancelled = (node: BrainstormGraphNode) => node.status === CANCELLED

function planSection({ item, node }: RecordEntry<"plan">, questions: QuestionSplit): OverviewSectionKey {
  if (isCancelled(node) || item.parked === "yes") return "parked"
  const isWaitingOnApproval = item.approved !== "yes" || !hasStarted(item)
  if (questions.openQuestions.length > 0 || isWaitingOnApproval) return "needsYou"
  return node.status === "landed" ? "landed" : "building"
}

const waveDot = (wave: BrainstormGraphNode): OverviewDot => WAVE_DOTS[wave.state ?? ""] ?? "working"
const isLiveWave = (wave: BrainstormGraphNode) => wave.state !== "merged" && wave.state !== "cancelled"
const isMergedWave = (wave: BrainstormGraphNode) => wave.state === "merged"

function worstDot(dots: readonly OverviewDot[]): OverviewDot {
  return dots.reduce((worst, dot) => (DOT_SEVERITY.indexOf(dot) > DOT_SEVERITY.indexOf(worst) ? dot : worst), "notYet")
}

function specificationDot(node: BrainstormGraphNode, waves: readonly BrainstormGraphNode[]): OverviewDot {
  const isEveryWaveMerged = waves.length > 0 && waves.every(isMergedWave)
  if (node.status === "landed" || isEveryWaveMerged) return "done"
  return worstDot(waves.filter(isLiveWave).map(waveDot))
}

function waveStage(wave: BrainstormGraphNode): string {
  const stage = wave.state ?? ""
  if (stage === "") return ""
  return waveStageLabel({ stage: stage as FactoryWaveStage, reason: null, interrupted: false }) ?? stage
}

function specificationStage(waves: readonly BrainstormGraphNode[], isPlanStarted: boolean): string {
  const firstLiveWave = waves.find(isLiveWave)
  if (firstLiveWave !== undefined) return waveStage(firstLiveWave)
  if (waves.some(isMergedWave)) return "merged"
  return isPlanStarted ? "waiting" : ""
}

const repoDirectory = (repo: string) => repo.replace(/\/+$/, "").split("/").pop() ?? ""

function detailStore(factoryPlans: readonly string[], repo: string): string | null {
  return factoryPlans.find((store) => store.split("/")[0] === repo) ?? factoryPlans[0] ?? null
}

function specificationLine(
  { item, node }: RecordEntry<"specification">, plan: RecordEntry<"plan">, brainstorm: Brainstorm, index: GraphIndex,
): SpecificationLine {
  const waves = (index.childrenById.get(node.id) ?? []).filter((child) => child.kind === "wave")
  const repo = repoDirectory(item.repo || brainstorm.repo)
  const isPlanCancelled = isCancelled(plan.node)
  const stageOfWaves = isPlanLoaded(plan.item.id, brainstorm) ? specificationStage(waves, hasStarted(plan.item)) : ""
  return {
    specification: item,
    repo,
    dot: isPlanCancelled ? "notYet" : specificationDot(node, waves),
    stage: isPlanCancelled ? CANCELLED : stageOfWaves,
    detailStore: detailStore(factoryPlansOf(plan.item), repo),
    waves: waves.map((wave) => waveLine(wave, index)),
  }
}

function waveLine(wave: BrainstormGraphNode, index: GraphIndex): WaveLine {
  const tasks = (index.childrenById.get(wave.id) ?? []).filter((child) => child.kind === "task")
  return {
    id: wave.id, title: wave.title, dot: waveDot(wave), stage: waveStage(wave), tasks: tasks.map((task) => taskLine(task, index)),
  }
}

function planDot(node: BrainstormGraphNode, specifications: readonly SpecificationLine[]): OverviewDot {
  if (node.status === "landed") return "done"
  if (isCancelled(node)) return "notYet"
  const dots = specifications.map((line) => line.dot)
  if (dots.includes("blocked")) return "blocked"
  if (dots.includes("working")) return "working"
  return dots.includes("landing") ? "landing" : "notYet"
}

const isParkAction = (action: WorkAction): action is ParkAction => action === "park" || action === "unpark"

const parkActionOf = (planId: string, work: WorkGraph | undefined): ParkAction | null =>
  work?.nodes.find((node) => node.id === planId)?.actions.find(isParkAction) ?? null

function ideaDot(node: BrainstormGraphNode): OverviewDot {
  if (node.status === "landed") return "done"
  return node.status === "building" ? "working" : "notYet"
}

/** An agent node as its row's entry; none for a node without its agent's data. */
export function agentEntry(node: BrainstormGraphNode): AgentEntry[] {
  if (node.agent === undefined) return []
  const { handle, role, tier } = node.agent
  return [{ handle, role, name: node.title, tier: tierOf(tier), tokens: node.tokens, cost: node.cost }]
}

/** The agents below `starts`, graph order, each once; the walk descends through waves and tasks only. */
function agentsBelow(starts: readonly BrainstormGraphNode[], index: GraphIndex): AgentEntry[] {
  const agentIds = new Set<string>()
  const visited = new Set(starts.map((node) => node.id))
  const pending = starts.flatMap((node) => index.childrenById.get(node.id) ?? [])
  for (let child = pending.pop(); child !== undefined; child = pending.pop()) {
    if (visited.has(child.id)) continue
    visited.add(child.id)
    if (child.kind === "agent") agentIds.add(child.id)
    else if (AGENT_PARENT_KINDS.has(child.kind)) pending.push(...(index.childrenById.get(child.id) ?? []))
  }
  return nodesInGraphOrder(agentIds, index).flatMap(agentEntry)
}

function taskLine(task: BrainstormGraphNode, index: GraphIndex): TaskLine {
  const agents = onFirstRead(() => agentsBelow([task], index))
  return { id: task.id, title: task.title, dot: TASK_DOTS[task.state ?? ""] ?? "working", get agents() { return agents() } }
}

const isOwnerAuthored = (decision: BrainstormDecision) => OWNER_AUTHORS.has(decision.by)

/** Owner decisions of an idea that name none of its questions in `from`. */
function ideaDecisions(draft: Draft<"idea">, index: GraphIndex): BrainstormDecision[] {
  const questionIds = new Set(draft.attachments.questions.map((line) => line.question.id))
  const isAnswer = (decision: BrainstormDecision) => (index.nodeById.get(decision.id)?.from ?? []).some((id) => questionIds.has(id))
  return draft.attachments.decisions.filter((decision) => isOwnerAuthored(decision) && !isAnswer(decision))
}

function orderedPoints(points: readonly BrainstormPoint[]): BrainstormPoint[] {
  const isOpen = (point: BrainstormPoint) => point.state === "open"
  return [...points.filter(isOpen), ...points.filter((point) => !isOpen(point))]
}

/** The log entries a plan's chain draws from. */
interface ChainSources {
  ideas: ReadonlyMap<string, RecordEntry<"idea">>
  questions: ReadonlyMap<string, RecordEntry<"question">>
  decisions: ReadonlyMap<string, RecordEntry<"decision">>
  specifications: ReadonlyMap<string, RecordEntry<"specification">>
  logPosition: ReadonlyMap<string, number>
}

const entriesById = <R extends BrainstormRecordName>(entries: RecordEntry<R>[]) => new Map(entries.map((entry) => [entry.item.id, entry]))

/** Ids of the chain kinds found walking `from` upward from `starts`, the starts excluded; decisions naming the plan are below it. */
function chainRecordIds(plan: BrainstormGraphNode, starts: readonly BrainstormGraphNode[], index: GraphIndex): Set<string> {
  const chainIds = new Set<string>()
  const visited = new Set(starts.map((node) => node.id))
  const pending = starts.flatMap((node) => node.from)
  for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
    const parent = index.nodeById.get(id)
    if (visited.has(id) || parent === undefined) continue
    visited.add(id)
    const isFactoryDecision = parent.kind === "decision" && parent.from.includes(plan.id)
    if (!CHAIN_KINDS.has(parent.kind) || isFactoryDecision) continue
    chainIds.add(id)
    pending.push(...parent.from)
  }
  return chainIds
}

/** The first of `ideaIds` a breadth-first walk up from `node` meets, through questions, decisions and specifications; null for none. */
function nearestIdea(node: BrainstormGraphNode, ideaIds: ReadonlySet<string>, index: GraphIndex): string | null {
  const visited = new Set([node.id])
  const queue = [...node.from]
  for (let position = 0; position < queue.length; position += 1) {
    const id = queue[position]
    const parent = index.nodeById.get(id)
    if (visited.has(id) || parent === undefined) continue
    visited.add(id)
    if (ideaIds.has(id)) return id
    if (PASS_THROUGH_KINDS.has(parent.kind)) queue.push(...parent.from)
  }
  return null
}

/** A plan's chain: one group per chain idea in log order, then the null group when non-empty; each record once, log order within. */
function chainOf(
  plan: RecordEntry<"plan">, ownSpecifications: readonly RecordEntry<"specification">[], sources: ChainSources,
  questionLineOf: QuestionLineOf, index: GraphIndex,
): ChainGroup[] {
  const chainIds = chainRecordIds(plan.node, [plan.node, ...ownSpecifications.map((spec) => spec.node)], index)
  const inChain = <R extends BrainstormRecordName>(source: ReadonlyMap<string, RecordEntry<R>>) => {
    const logPositionOf = ({ item }: RecordEntry<R>) => sources.logPosition.get(item.id) ?? 0
    return [...chainIds].flatMap((id) => source.get(id) ?? []).sort((first, second) => logPositionOf(first) - logPositionOf(second))
  }
  const ideas = inChain(sources.ideas)
  const questions = inChain(sources.questions)
  const questionIds = new Set(questions.map(({ item }) => item.id))
  const answersChainQuestion = ({ node }: RecordEntry<"decision">) => node.from.some((id) => questionIds.has(id))
  const decisions = inChain(sources.decisions).filter((decision) => !answersChainQuestion(decision))
  const specifications = inChain(sources.specifications)

  const ideaIds = new Set(ideas.map(({ item }) => item.id))
  const emptyGroup = (idea: BrainstormIdea | null): ChainGroup => ({ idea, questions: [], decisions: [], specifications: [] })
  const groupById = new Map<string | null, ChainGroup>(ideas.map(({ item }) => [item.id, emptyGroup(item)]))
  const nullGroup = emptyGroup(null)
  const groupOf = (node: BrainstormGraphNode) => groupById.get(nearestIdea(node, ideaIds, index)) ?? nullGroup
  for (const entry of questions) groupOf(entry.node).questions.push(questionLineOf(entry))
  for (const { item, node } of decisions) groupOf(node).decisions.push(item)
  for (const { item, node } of specifications) groupOf(node).specifications.push(item)

  const isNullGroupEmpty = nullGroup.questions.length + nullGroup.decisions.length + nullGroup.specifications.length === 0
  return [...groupById.values(), ...(isNullGroupEmpty ? [] : [nullGroup])]
}

/** `build`'s value, built when it is first asked for and kept: what a closed card holds costs nothing. */
function onFirstRead<T>(build: () => T): () => T {
  let built: { value: T } | null = null
  return () => (built ??= { value: build() }).value
}

/** The points by each record their `from` names, log order. */
function pointsByRecordId(points: readonly BrainstormPoint[]): Map<string, BrainstormPoint[]> {
  const pointsByRecord = new Map<string, BrainstormPoint[]>()
  for (const point of points) {
    for (const recordId of new Set(point.from ?? [])) {
      const known = pointsByRecord.get(recordId)
      if (known === undefined) pointsByRecord.set(recordId, [point])
      else known.push(point)
    }
  }
  return pointsByRecord
}

function sortCards(section: OverviewSectionKey, cards: readonly OverviewCard[]): OverviewCard[] {
  if (section === "landed") {
    const byAtDescending = (first: OverviewCard, second: OverviewCard) => recordOf(second).at.localeCompare(recordOf(first).at)
    const plans = cards.filter((card) => card.kind === "plan").sort(byAtDescending)
    const ideas = cards.filter((card) => card.kind === "idea").sort(byAtDescending)
    return [...plans, ...ideas]
  }
  return [...cards].sort((first, second) => priorityOf(second) - priorityOf(first))
}

const recordOf = (card: OverviewCard): BrainstormIdea | BrainstormPlan => (card.kind === "idea" ? card.idea : card.plan)
/** The factory's default priority for an item without one. */
const DEFAULT_PRIORITY = 0
const priorityOf = (card: OverviewCard): number => recordOf(card).priority ?? DEFAULT_PRIORITY

/** The Brainstorm tab's sections, non-empty ones only, in OVERVIEW_SECTIONS order; ideas before plans on equal priority. */
export function brainstormOverview(brainstorm: Brainstorm): OverviewSection[] {
  const index = indexGraph(brainstorm.graph.nodes)
  const ideaEntries = recordEntries(brainstorm, "idea", index)
  const planEntries = recordEntries(brainstorm, "plan", index)
  const ideaIds = new Set(ideaEntries.map((entry) => entry.item.id))
  const decisionEntries = recordEntries(brainstorm, "decision", index)
  const answersByQuestion = decisionsByParent(decisionEntries)
  const ideaLogPosition = new Map(ideaEntries.map((entry, position) => [entry.item.id, position]))
  const questionLineOf: QuestionLineOf = ({ item, node }) => {
    const ideaIdsInReach = [...reachOf(node, index)].filter((id) => ideaLogPosition.has(id))
    const byLogOrder = (first: string, second: string) => (ideaLogPosition.get(first) ?? 0) - (ideaLogPosition.get(second) ?? 0)
    return { question: item, answers: answersByQuestion.get(item.id) ?? [], ideaIds: ideaIdsInReach.sort(byLogOrder) }
  }
  const attachmentsById = collectAttachments(brainstorm, index, [...ideaIds, ...planEntries.map((entry) => entry.item.id)], questionLineOf)
  const specificationEntries = recordEntries(brainstorm, "specification", index)
  const questionEntries = recordEntries(brainstorm, "question", index)
  const logPosition = new Map([...ideaEntries, ...questionEntries, ...decisionEntries, ...specificationEntries].map(({ item }, position) => [item.id, position]))
  const chainSources: ChainSources = {
    ideas: entriesById(ideaEntries), questions: entriesById(questionEntries), decisions: entriesById(decisionEntries),
    specifications: entriesById(specificationEntries), logPosition,
  }

  const draftOf = <R extends "idea" | "plan">(
    entry: RecordEntry<R>, sectionOf: (entry: RecordEntry<R>, questions: QuestionSplit) => OverviewSectionKey,
  ): Draft<R> => {
    const attachments = attachmentsById.get(entry.item.id) ?? emptyAttachments()
    const questions = splitQuestions(attachments.questions)
    return { entry, attachments, ...questions, section: sectionOf(entry, questions) }
  }
  const ideaDrafts = ideaEntries.map((entry) => draftOf(entry, ideaSection))
  const planDrafts = planEntries.map((entry) => draftOf(entry, planSection))

  const specificationsByPlanName = Map.groupBy(specificationEntries, ({ item }) => item.plan_name)
  const specificationsOf = ({ item }: RecordEntry<"plan">) => specificationsByPlanName.get(item.plan_name) ?? []
  const pointsByRecord = pointsByRecordId(brainstorm.logs.point.items)
  const specificationLinesById = new Map(planDrafts.map(({ entry }) => [
    entry.item.id, specificationsOf(entry).map((spec) => specificationLine(spec, entry, brainstorm, index)),
  ]))
  const ideaIdsOfPlan = new Map(planDrafts.map(({ entry }) => {
    const reachingNodes = [entry.node, ...specificationsOf(entry).map((spec) => spec.node)]
    const reached = new Set(reachingNodes.flatMap((node) => [...reachOf(node, index)]))
    return [entry.item.id, ideaEntries.filter((idea) => reached.has(idea.item.id)).map((idea) => idea.item.id)]
  }))

  const planIdsOfIdea = new Map<string, string[]>()
  for (const [planId, ideaIds] of ideaIdsOfPlan) {
    for (const ideaId of ideaIds) planIdsOfIdea.set(ideaId, [...(planIdsOfIdea.get(ideaId) ?? []), planId])
  }

  const dotById = new Map<string, OverviewDot>()
  const referenceTitleById = new Map<string, string>()
  for (const { entry, section } of ideaDrafts) {
    dotById.set(entry.item.id, section === "needsYou" ? "needsYou" : ideaDot(entry.node))
    referenceTitleById.set(entry.item.id, entry.item.title ?? "")
  }
  for (const { entry, section } of planDrafts) {
    const lines = specificationLinesById.get(entry.item.id) ?? []
    dotById.set(entry.item.id, section === "needsYou" ? "needsYou" : planDot(entry.node, lines))
    referenceTitleById.set(entry.item.id, entry.item.plan_name ?? "")
  }
  const referenceTo = (id: string): CardReference => ({ id, title: referenceTitleById.get(id) ?? "", dot: dotById.get(id) ?? "notYet" })

  const ideaCards = ideaDrafts.map((draft): IdeaCard => {
    const { item } = draft.entry
    const planIds = planIdsOfIdea.get(item.id) ?? []
    const agents = onFirstRead(() => agentsBelow(draft.attachments.tasks, index))
    return {
      kind: "idea", idea: item, id: item.id, title: item.title ?? "", dot: dotById.get(item.id) ?? "notYet",
      openQuestions: draft.openQuestions, answeredQuestions: draft.answeredQuestions,
      get agents() { return agents() },
      decisions: ideaDecisions(draft, index),
      plans: planIds.map(referenceTo),
      tasks: draft.attachments.tasks.map((task) => taskLine(task, index)),
    }
  })
  const planCards = planDrafts.map((draft): PlanCard => {
    const { item, node } = draft.entry
    const specifications = specificationLinesById.get(item.id) ?? []
    const ownSpecifications = specificationsOf(draft.entry)
    const landedCount = ownSpecifications.filter((spec) => spec.node.status === "landed").length
    const agents = onFirstRead(() => agentsBelow([node, ...ownSpecifications.map((spec) => spec.node)], index))
    const chain = onFirstRead(() => chainOf(draft.entry, ownSpecifications, chainSources, questionLineOf, index))
    const settled = brainstorm.settledPlans?.[item.id]
    const tree = onFirstRead(() => settled === undefined
      ? planTree({ plan: node, specifications: ownSpecifications, planPoints: draft.attachments.points, pointsByRecord }, index)
      : settledPlanTree(node, settled))
    return {
      kind: "plan", plan: item, id: item.id, title: item.plan_name ?? "", dot: dotById.get(item.id) ?? "notYet",
      openQuestions: draft.openQuestions, answeredQuestions: draft.answeredQuestions,
      get agents() { return agents() },
      isLoaded: isPlanLoaded(item.id, brainstorm),
      isApproved: item.approved === "yes",
      isParked: item.parked === "yes",
      parkAction: parkActionOf(item.id, brainstorm.work),
      hasStarted: hasStarted(item),
      isCancelled: isCancelled(node),
      ideas: (ideaIdsOfPlan.get(item.id) ?? []).map(referenceTo),
      get chain() { return chain() },
      specifications,
      landedCount,
      points: orderedPoints(draft.attachments.points),
      factoryDecisions: draft.attachments.decisions.filter((decision) => !isOwnerAuthored(decision)),
      feedback: draft.attachments.feedback,
      cost: node.cost,
      get tree() { return tree() },
    }
  })

  const sectionById = new Map([...ideaDrafts, ...planDrafts].map((draft) => [draft.entry.item.id, draft.section]))
  const allCards: OverviewCard[] = [...ideaCards, ...planCards]
  return OVERVIEW_SECTIONS.flatMap((key): OverviewSection[] => {
    const cards = allCards.filter((card) => sectionById.get(card.id) === key)
    if (cards.length === 0) return []
    return [{ key, title: SECTION_TITLES[key], isOpenAtFirst: !CLOSED_AT_FIRST.has(key), cards: sortCards(key, cards) }]
  })
}
