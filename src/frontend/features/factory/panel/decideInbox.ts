// The factory overview's Decide inbox model: every item that needs the owner, each once. Pure, no React; DecideInbox.tsx draws it.
// Consumes the brainstorm overview's cards (./brainstormOverview) and the backend's open structured asks (contract decision-asks-api).
// - Rule: only structured asks, open brainstorm questions and plans awaiting approval. Coder questions (tasks in `waiting_answer`),
//   blocked or interrupted tasks and orchestrator asks are the supervisor's, never the owner's inbox
// - Structured asks: each open ask once; its row shows the question and, as its context, the recommended option's label
// - Brainstorm questions: the open questions of the cards waiting on the owner (dot `needsYou`); a question several cards hold
//   (an idea and its plan) is one item naming every holder
// - Plan approvals: plans with specifications, neither approved nor started nor cancelled nor parked
// - Order: most blocking kind first (`KIND_ORDER`), then oldest first, so what waited longest is on top
// - `decisionsByNode` files the same items under the plans, waves and tasks of the factory's `work` graph for the plan graph
import type { Ask } from "@/lib/domain/decisions"
import type { WorkGraph } from "agent-factory/answers"
import type { OverviewCard, PlanCard, QuestionLine } from "./brainstormOverview"

export type DecisionKind = "structuredAsk" | "brainstormQuestion" | "planApproval"

/** Kinds by how much they block, first the most: an asker waits, planning waits, a start waits. */
const KIND_ORDER: readonly DecisionKind[] = ["structuredAsk", "brainstormQuestion", "planApproval"]

interface DecisionBase {
  /** Unique over all kinds: `<kind prefix>:<record or task id>`. */
  id: string
  /** One line: the question's title, the ask's question, the plan's title. */
  title: string
  /** What it belongs to: idea or plan names; a structured ask's recommended option. */
  context: string
  /** ISO time since it waits. */
  at: string
  /** Markdown shown when expanded; "" for none. */
  text: string
}
export type DecisionItem = DecisionBase & (
  | { kind: "brainstormQuestion"; line: QuestionLine }
  | { kind: "planApproval"; planId: string }
  | { kind: "structuredAsk"; ask: Ask }
)

export const questionDecisionId = (questionId: string) => `question:${questionId}`
const planDecisionId = (planId: string) => `plan:${planId}`
const askDecisionId = (askId: string) => `ask:${askId}`

/** Every open question of the cards waiting on the owner once, with the titles of the cards holding it, ideas first. */
function brainstormQuestions(cards: readonly OverviewCard[]): DecisionItem[] {
  const waitingCards = cards.filter((card) => card.dot === "needsYou").toSorted((first, second) =>
    Number(first.kind === "plan") - Number(second.kind === "plan"))
  const holdersById = new Map<string, { line: QuestionLine; holders: string[] }>()
  for (const card of waitingCards) {
    for (const line of card.openQuestions) {
      const entry = holdersById.get(line.question.id) ?? { line, holders: [] }
      if (!entry.holders.includes(card.title)) entry.holders.push(card.title)
      holdersById.set(line.question.id, entry)
    }
  }
  return [...holdersById.values()].map(({ line, holders }) => ({
    kind: "brainstormQuestion", id: questionDecisionId(line.question.id), line,
    title: line.question.title ?? "", context: holders.join(", "), at: line.question.at, text: line.question.text ?? "",
  }))
}

const isAwaitingApproval = (card: PlanCard) => !card.isApproved && !card.hasStarted && !card.isCancelled && !card.isParked && card.specifications.length > 0

function planApprovals(cards: readonly OverviewCard[]): DecisionItem[] {
  const plans = cards.filter((card): card is PlanCard => card.kind === "plan").filter(isAwaitingApproval)
  return plans.map((card) => ({
    kind: "planApproval", id: planDecisionId(card.id), planId: card.id, title: card.title,
    context: card.ideas.map((idea) => idea.title).join(", ") || "plan", at: card.plan.at,
    text: card.specifications.map((line) => `- ${line.specification.title ?? ""}`).join("\n"),
  }))
}

/** The index of the ask's recommended option; the contract guarantees exactly one. */
export const recommendedIndex = (ask: Ask): number => ask.options.findIndex((option) => option.recommended)

function askItems(asks: readonly Ask[]): DecisionItem[] {
  return asks.map((ask) => ({
    kind: "structuredAsk", id: askDecisionId(ask.id), ask, title: ask.question,
    context: `→ ${ask.options[recommendedIndex(ask)]?.label ?? ""}`, at: ask.at, text: "",
  }))
}

/** What needs the owner: most blocking kind first, oldest first within a kind. */
export function decisionItems(cards: readonly OverviewCard[], asks: readonly Ask[] = []): DecisionItem[] {
  const items = [...brainstormQuestions(cards), ...askItems(asks), ...planApprovals(cards)]
  const kindRank = (item: DecisionItem) => KIND_ORDER.indexOf(item.kind)
  return items.toSorted((first, second) => kindRank(first) - kindRank(second) || first.at.localeCompare(second.at))
}

/** The items by the node of `work` each belongs to, in their order; an item without such a node is in the inbox alone. */
export function decisionsByNode(
  items: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph,
): Map<string, DecisionItem[]> {
  const planIdsByQuestionId = new Map<string, string[]>()
  for (const card of cards.filter(({ kind }) => kind === "plan")) {
    for (const { question } of card.openQuestions) {
      planIdsByQuestionId.set(question.id, [...(planIdsByQuestionId.get(question.id) ?? []), card.id])
    }
  }
  const nodeIdsOf = (item: DecisionItem): readonly (string | null | undefined)[] => {
    if (item.kind === "planApproval") return [item.planId]
    if (item.kind === "structuredAsk") return [item.ask.asker.task ?? item.ask.asker.wave]
    return planIdsByQuestionId.get(item.line.question.id) ?? []
  }

  const workIds = new Set(work.nodes.map((node) => node.id))
  const itemsByNodeId = new Map<string, DecisionItem[]>()
  for (const item of items) {
    for (const nodeId of nodeIdsOf(item)) {
      if (nodeId && workIds.has(nodeId)) itemsByNodeId.set(nodeId, [...(itemsByNodeId.get(nodeId) ?? []), item])
    }
  }
  return itemsByNodeId
}

/** The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other. */
export function answerOptions(text: string): string[] {
  const listed = [...text.matchAll(/(?:^|\s)\(([a-h])\)\s/g)].map((match) => match[1])
  const letters: string[] = []
  for (const letter of listed) {
    const expected = String.fromCharCode("a".charCodeAt(0) + letters.length)
    if (letter === expected) letters.push(letter)
  }
  return letters.length >= 2 ? letters : []
}

const MS_PER_MINUTE = 60_000

/** How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks. */
export function ageLabel(at: string, nowMs: number): string {
  const minutes = Math.max(0, Math.floor((nowMs - Date.parse(at)) / MS_PER_MINUTE))
  if (Number.isNaN(minutes)) return ""
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h`
  const days = Math.floor(hours / 24)
  return days < 7 ? `${days}d` : `${Math.floor(days / 7)}w`
}
