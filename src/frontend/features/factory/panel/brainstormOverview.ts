// The factory overview's model: every idea and plan of a brainstorm once, as a card in one section, with all that belongs to it.
// - Lines and agents keep the order of the factory's logs and graph
// - A record without its graph node, an unknown node kind and a dangling id are skipped, never thrown on
// - Items older than a field lack it: empty title, no factory plans, priority 0
import {
  type AgentType, type BrainstormRecordName, type GraphNodeKind, type GraphTokens, type Tier, type WorkAction, type WorkGraph,
} from "agent-factory/answers"
import {
  type Brainstorm, type BrainstormDecision, type BrainstormGraphNode, type BrainstormIdea, type BrainstormItem, type BrainstormPlan,
  type BrainstormPoint, type BrainstormQuestion, type BrainstormSpecification,
} from "@/lib/domain/brainstorm"
import { baseName, trimSlash } from "@/lib/paths"
import type { StateLook } from "./planGraph/planGraphModel"
import { childrenOfKind, LOOK_BY_STATUS, planStatus, specificationStatus, tierOf, workStatus, type WorkStatus } from "./planStatus"

export const OVERVIEW_SECTIONS = ["building", "next", "landed", "ideas", "parked"] as const
export type OverviewSectionKey = (typeof OVERVIEW_SECTIONS)[number]
export interface OverviewSection { key: OverviewSectionKey; cards: OverviewCard[] }

/** An idea or plan that waits for the owner's answer or approval. */
export const NEEDS_YOU_LOOK: StateLook = { label: "Needs you", tone: "owner" }

/** An open question has no `answers`. `ideaIds` are the ideas it belongs to, which an answer names beside the question. */
export interface QuestionLine { question: BrainstormQuestion; answers: BrainstormDecision[]; ideaIds: string[] }
/** An idea's or plan's card named on another card. */
export interface CardReference { id: string; title: string; look: StateLook }
/** `handle` opens the agent's page; `tier` is null also for one the frontend does not know. */
export interface AgentEntry {
  handle: string; role: AgentType; name: string; tier: Tier | null; tokens: Pick<GraphTokens, "input" | "output"> | null; cost: number | null
}
/** A fast-lane task an idea led to. */
export interface TaskLine { id: string; title: string; look: StateLook; agents: AgentEntry[] }
export interface SpecificationLine {
  specification: BrainstormSpecification
  /** The repository's directory name. */
  repo: string
  look: StateLook
  waves: { id: string; taskIds: string[] }[]
  openPointCount: number
}

/** What a plan comes from beside its ideas: each record once, in log order. */
export interface PlanChain {
  questions: QuestionLine[]
  /** Without the answers to `questions`. */
  decisions: BrainstormDecision[]
  /** Those of other plans. */
  specifications: BrainstormSpecification[]
}

interface CardBase {
  /** The idea's or plan's record id. */
  id: string
  title: string
  look: StateLook
  openQuestions: QuestionLine[]
  answeredQuestions: QuestionLine[]
}
export type ParkAction = Extract<WorkAction, "park" | "unpark">

export interface IdeaCard extends CardBase {
  kind: "idea"
  idea: BrainstormIdea
  /** The owner's decisions that answer none of its questions. */
  decisions: BrainstormDecision[]
  plans: CardReference[]
  tasks: TaskLine[]
}
export interface PlanCard extends CardBase {
  kind: "plan"
  plan: BrainstormPlan
  /** False for an ended plan whose waves, agents, points and feedback the answer left out. */
  isLoaded: boolean
  isApproved: boolean
  isParked: boolean
  /** What the factory offers for the plan; null for neither. */
  parkAction: ParkAction | null
  hasStarted: boolean
  /** Started, and neither landed nor cancelled. */
  isBuilding: boolean
  /** Every wave of its factory plans cancelled, none landed: set aside, no live work. */
  isCancelled: boolean
  ideas: CardReference[]
  chain: PlanChain
  specifications: SpecificationLine[]
  /** Open ones first. */
  points: BrainstormPoint[]
  /** Known also while `points` are not loaded. */
  openPointCount: number
  factoryDecisions: BrainstormDecision[]
  feedback: BrainstormItem<"feedback">[]
}
export type OverviewCard = IdeaCard | PlanCard

/** Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. */
export const isOwnedBy = (card: OverviewCard, ownerIds: ReadonlySet<string>): boolean =>
  ((card.kind === "idea" ? card.idea : card.plan).sessions ?? []).some((session) => ownerIds.has(session))

/** The authors that write for the owner; every other one is a factory role. */
const OWNER_AUTHORS: ReadonlySet<string> = new Set(["user", "supervisor"])
/** The kinds between a record and the ideas and plans it belongs to. */
const PASS_THROUGH_KINDS: ReadonlySet<GraphNodeKind> = new Set(["question", "decision", "specification"])
/** The kinds of a plan's chain; with ideas, so that a parent idea's chain is followed. */
const CHAIN_KINDS: ReadonlySet<GraphNodeKind> = new Set(["idea", "question", "decision", "specification"])

interface GraphIndex {
  nodeById: Map<string, BrainstormGraphNode>
  positionById: Map<string, number>
  childrenById: Map<string, BrainstormGraphNode[]>
}
interface RecordEntry<R extends BrainstormRecordName> { item: BrainstormItem<R>; node: BrainstormGraphNode }

/** What belongs to one idea or plan. */
interface Attachments {
  questions: QuestionLine[]
  decisions: BrainstormDecision[]
  points: BrainstormPoint[]
  feedback: BrainstormItem<"feedback">[]
  tasks: BrainstormGraphNode[]
}

interface QuestionSplit { openQuestions: QuestionLine[]; answeredQuestions: QuestionLine[] }

/** What of a card does not depend on another card's look. */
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

/** A log's items that have a graph node of their kind. */
function recordEntries<R extends BrainstormRecordName>(brainstorm: Brainstorm, kind: R, index: GraphIndex): RecordEntry<R>[] {
  const items: readonly BrainstormItem<R>[] = brainstorm.logs[kind].items
  return items.flatMap((item) => {
    const node = index.nodeById.get(item.id)
    return node?.kind === kind ? [{ item, node }] : []
  })
}

/** The ids of the ideas and plans `node` belongs to. */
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

type QuestionLineOf = (entry: RecordEntry<"question">) => QuestionLine

const emptyAttachments = (): Attachments => ({ questions: [], decisions: [], points: [], feedback: [], tasks: [] })

const isFastLaneTask = (node: BrainstormGraphNode, index: GraphIndex) =>
  node.kind === "task" && !node.from.some((id) => index.nodeById.get(id)?.kind === "wave")

/** What belongs to each card of `cardIds`. */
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

/** The decisions by each id their `from` names. */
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

const factoryPlansOf = (plan: BrainstormPlan): readonly string[] => plan.factory_plans ?? []
const hasStarted = (plan: BrainstormPlan) => factoryPlansOf(plan).length > 0
const isPlanLoaded = (planId: string, { settledPlans }: Brainstorm) => settledPlans?.[planId] === undefined

const isCancelled = (node: BrainstormGraphNode) => node.status === "cancelled"

function ideaSection({ item, node }: RecordEntry<"idea">): OverviewSectionKey {
  if (item.parked === "yes") return "parked"
  return node.status === "landed" ? "landed" : "ideas"
}

function planSection({ item, node }: RecordEntry<"plan">, status: WorkStatus): OverviewSectionKey {
  if (isCancelled(node) || item.parked === "yes") return "parked"
  if (status === "done") return "landed"
  return hasStarted(item) && status !== "waiting" ? "building" : "next"
}

interface Approval { isApproved: boolean; hasStarted: boolean; isCancelled: boolean; isParked: boolean; specifications: readonly unknown[] }
const approvalOf = <S>({ item, node }: RecordEntry<"plan">, specifications: readonly S[]) => ({
  isApproved: item.approved === "yes", hasStarted: hasStarted(item), isCancelled: isCancelled(node), isParked: item.parked === "yes", specifications,
})

/** A draft without goals has nothing to approve yet. */
export const isAwaitingApproval = (plan: Approval): boolean =>
  !plan.isApproved && !plan.hasStarted && !plan.isCancelled && !plan.isParked && plan.specifications.length > 0


const openPointCount = (points: readonly BrainstormPoint[]) => points.filter((point) => point.state === "open").length

function specificationLine(
  { item, node }: RecordEntry<"specification">, plan: RecordEntry<"plan">, points: readonly BrainstormPoint[], brainstorm: Brainstorm, index: GraphIndex,
): SpecificationLine {
  const waves = (index.childrenById.get(node.id) ?? []).filter((child) => child.kind === "wave")
  const repo = baseName(trimSlash(item.repo || brainstorm.repo))
  return {
    specification: item,
    repo,
    look: LOOK_BY_STATUS[isCancelled(plan.node) ? "cancelled" : specificationStatus(node, index)],
    waves: waves.map(({ id }) => ({ id, taskIds: (index.childrenById.get(id) ?? []).filter((child) => child.kind === "task").map((task) => task.id) })),
    openPointCount: openPointCount(points),
  }
}

const isParkAction = (action: WorkAction): action is ParkAction => action === "park" || action === "unpark"

const parkActionOf = (planId: string, work: WorkGraph): ParkAction | null =>
  work.nodes.find((node) => node.id === planId)?.actions.find(isParkAction) ?? null

function ideaStatus(node: BrainstormGraphNode): WorkStatus {
  if (node.status === "landed") return "done"
  return node.status === "building" ? "running" : "waiting"
}

/** None for a node without its agent's data. */
export function agentEntry(node: BrainstormGraphNode): AgentEntry[] {
  if (node.agent === undefined) return []
  const { handle, role, tier } = node.agent
  return [{ handle, role, name: node.title, tier: tierOf(tier), tokens: node.tokens, cost: node.cost }]
}

const taskAgents = (tasks: readonly BrainstormGraphNode[], index: GraphIndex): AgentEntry[] =>
  childrenOfKind(tasks, "agent", index).flatMap(agentEntry)

function taskLine(task: BrainstormGraphNode, index: GraphIndex): TaskLine {
  const agents = onFirstRead(() => taskAgents([task], index))
  return { id: task.id, title: task.title, look: LOOK_BY_STATUS[workStatus(task.state)], get agents() { return agents() } }
}

const isOwnerAuthored = (decision: BrainstormDecision) => OWNER_AUTHORS.has(decision.by)

/** The owner's decisions that answer none of the idea's questions. */
function ideaDecisions(draft: Draft<"idea">, index: GraphIndex): BrainstormDecision[] {
  const questionIds = new Set(draft.attachments.questions.map((line) => line.question.id))
  const isAnswer = (decision: BrainstormDecision) => (index.nodeById.get(decision.id)?.from ?? []).some((id) => questionIds.has(id))
  return draft.attachments.decisions.filter((decision) => isOwnerAuthored(decision) && !isAnswer(decision))
}

function orderedPoints(points: readonly BrainstormPoint[]): BrainstormPoint[] {
  const isOpen = (point: BrainstormPoint) => point.state === "open"
  return [...points.filter(isOpen), ...points.filter((point) => !isOpen(point))]
}

/** The entries of a whole brainstorm, in log order. */
interface ChainSources {
  questions: readonly RecordEntry<"question">[]
  decisions: readonly RecordEntry<"decision">[]
  specifications: readonly RecordEntry<"specification">[]
}

/** The ids of what `starts` come from, without the starts and the decisions the factory took on `plan`. */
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

function chainOf(
  plan: RecordEntry<"plan">, ownSpecifications: readonly RecordEntry<"specification">[], sources: ChainSources,
  questionLineOf: QuestionLineOf, index: GraphIndex,
): PlanChain {
  const chainIds = chainRecordIds(plan.node, [plan.node, ...ownSpecifications.map((spec) => spec.node)], index)
  const inChain = <R extends BrainstormRecordName>(entries: readonly RecordEntry<R>[]) => entries.filter(({ item }) => chainIds.has(item.id))
  const questions = inChain(sources.questions)
  const questionIds = new Set(questions.map(({ item }) => item.id))
  const answersChainQuestion = ({ node }: RecordEntry<"decision">) => node.from.some((id) => questionIds.has(id))
  const decisions = inChain(sources.decisions).filter((decision) => !answersChainQuestion(decision))
  return {
    questions: questions.map(questionLineOf),
    decisions: decisions.map(({ item }) => item),
    specifications: inChain(sources.specifications).map(({ item }) => item),
  }
}

/** `build`'s value, built when first asked for, since most cards stay closed. */
function onFirstRead<T>(build: () => T): () => T {
  let built: { value: T } | null = null
  return () => (built ??= { value: build() }).value
}

const recordOf = (card: OverviewCard): BrainstormIdea | BrainstormPlan => (card.kind === "idea" ? card.idea : card.plan)
/** The factory's own default. */
const DEFAULT_PRIORITY = 0
const priorityOf = (card: OverviewCard): number => recordOf(card).priority ?? DEFAULT_PRIORITY

/** The points by each record their `from` names. */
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

/** The sections that have cards, in OVERVIEW_SECTIONS order; a section's cards by priority. */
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
  const chainSources: ChainSources = {
    questions: recordEntries(brainstorm, "question", index), decisions: decisionEntries, specifications: specificationEntries,
  }

  const draftOf = <R extends "idea" | "plan">(entry: RecordEntry<R>, section: OverviewSectionKey): Draft<R> => {
    const attachments = attachmentsById.get(entry.item.id) ?? emptyAttachments()
    return { entry, attachments, ...splitQuestions(attachments.questions), section }
  }
  const specificationsByPlanName = Map.groupBy(specificationEntries, ({ item }) => item.plan_name)
  const specificationsOf = ({ item }: RecordEntry<"plan">) => specificationsByPlanName.get(item.plan_name) ?? []
  const statusById = new Map(planEntries.map((entry) =>
    [entry.item.id, planStatus(entry.node, specificationsOf(entry).map(({ node }) => node), index)]))
  const planStatusOf = ({ item }: RecordEntry<"plan">) => statusById.get(item.id) ?? "waiting"
  const ideaDrafts = ideaEntries.map((entry) => draftOf(entry, ideaSection(entry)))
  const planDrafts = planEntries.map((entry) => draftOf(entry, planSection(entry, planStatusOf(entry))))

  const pointsByRecord = pointsByRecordId(brainstorm.logs.point.items)
  const specificationLinesById = new Map(planDrafts.map(({ entry }) => [
    entry.item.id, specificationsOf(entry).map((spec) => specificationLine(spec, entry, pointsByRecord.get(spec.item.id) ?? [], brainstorm, index)),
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

  const lookById = new Map<string, StateLook>()
  const referenceTitleById = new Map<string, string>()
  const needsOwner = ({ section, openQuestions }: Draft<"idea" | "plan">) => section !== "parked" && openQuestions.length > 0
  for (const draft of ideaDrafts) {
    const { entry } = draft
    lookById.set(entry.item.id, needsOwner(draft) ? NEEDS_YOU_LOOK : LOOK_BY_STATUS[ideaStatus(entry.node)])
    referenceTitleById.set(entry.item.id, entry.item.title ?? "")
  }
  for (const draft of planDrafts) {
    const { entry } = draft
    const approval = approvalOf(entry, specificationsOf(entry))
    const isOwnerAsked = needsOwner(draft) || isAwaitingApproval(approval)
    // A parked draft's architect has run, but nothing is being built
    const isParkedDraft = draft.section === "parked" && !approval.isCancelled
    const workLook = LOOK_BY_STATUS[isParkedDraft ? "waiting" : planStatusOf(entry)]
    lookById.set(entry.item.id, isOwnerAsked ? NEEDS_YOU_LOOK : workLook)
    referenceTitleById.set(entry.item.id, entry.item.plan_name ?? "")
  }
  const lookOf = (id: string): StateLook => lookById.get(id) ?? LOOK_BY_STATUS.waiting
  const referenceTo = (id: string): CardReference => ({ id, title: referenceTitleById.get(id) ?? "", look: lookOf(id) })

  const ideaCards = ideaDrafts.map((draft): IdeaCard => {
    const { item } = draft.entry
    const planIds = planIdsOfIdea.get(item.id) ?? []
    return {
      kind: "idea", idea: item, id: item.id, title: item.title ?? "", look: lookOf(item.id),
      openQuestions: draft.openQuestions, answeredQuestions: draft.answeredQuestions,
      decisions: ideaDecisions(draft, index),
      plans: planIds.map(referenceTo),
      tasks: draft.attachments.tasks.map((task) => taskLine(task, index)),
    }
  })
  const planCards = planDrafts.map((draft): PlanCard => {
    const { item, node } = draft.entry
    const specifications = specificationLinesById.get(item.id) ?? []
    const ownSpecifications = specificationsOf(draft.entry)
    const chain = onFirstRead(() => chainOf(draft.entry, ownSpecifications, chainSources, questionLineOf, index))
    return {
      kind: "plan", plan: item, id: item.id, title: item.plan_name ?? "", look: lookOf(item.id),
      openQuestions: draft.openQuestions, answeredQuestions: draft.answeredQuestions,
      isLoaded: isPlanLoaded(item.id, brainstorm),
      ...approvalOf(draft.entry, specifications),
      parkAction: parkActionOf(item.id, brainstorm.work),
      isBuilding: hasStarted(item) && node.status !== "landed" && !isCancelled(node),
      ideas: (ideaIdsOfPlan.get(item.id) ?? []).map(referenceTo),
      get chain() { return chain() },
      specifications,
      points: orderedPoints(draft.attachments.points),
      openPointCount: brainstorm.settledPlans?.[item.id]?.openPoints ?? openPointCount(draft.attachments.points),
      factoryDecisions: draft.attachments.decisions.filter((decision) => !isOwnerAuthored(decision)),
      feedback: draft.attachments.feedback,
    }
  })

  const sectionById = new Map([...ideaDrafts, ...planDrafts].map((draft) => [draft.entry.item.id, draft.section]))
  const allCards: OverviewCard[] = [...ideaCards, ...planCards]
  return OVERVIEW_SECTIONS.flatMap((key): OverviewSection[] => {
    const cards = allCards.filter((card) => sectionById.get(card.id) === key)
    if (cards.length === 0) return []
    return [{ key, cards: cards.toSorted((first, second) => priorityOf(second) - priorityOf(first)) }]
  })
}
