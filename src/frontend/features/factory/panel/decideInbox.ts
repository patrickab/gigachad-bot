// The model of the Decide inbox: open brainstorm questions and plans awaiting approval, each once.
// A task that waits for an answer or is blocked is the supervisor's and never stands here.
import type { WorkGraph } from "agent-factory/answers"
import type { OverviewCard, PlanCard, QuestionLine } from "./brainstormOverview"

export type DecisionKind = "brainstormQuestion" | "planApproval"

/** The most blocking first. */
const KIND_ORDER: readonly DecisionKind[] = ["brainstormQuestion", "planApproval"]

interface DecisionBase {
  /** Unique over all kinds. */
  id: string
  title: string
  /** The ideas or plans it belongs to. */
  context: string
  /** ISO time since when it waits. */
  at: string
  /** Markdown, "" for none. */
  text: string
}
export type DecisionItem = DecisionBase & (
  | { kind: "brainstormQuestion"; line: QuestionLine }
  | { kind: "planApproval"; planId: string }
)

export const questionDecisionId = (questionId: string) => `question:${questionId}`
const planDecisionId = (planId: string) => `plan:${planId}`

/** The open questions of the cards that need the owner; one that several cards hold is one item naming them all, ideas first. */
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

/** What needs the owner: most blocking kind first, oldest first within a kind. */
export function decisionItems(cards: readonly OverviewCard[]): DecisionItem[] {
  const items = [...brainstormQuestions(cards), ...planApprovals(cards)]
  const kindRank = (item: DecisionItem) => KIND_ORDER.indexOf(item.kind)
  return items.toSorted((first, second) => kindRank(first) - kindRank(second) || first.at.localeCompare(second.at))
}

/** The items by the nodes of `work` they belong to; one without such a node is left out. */
export function decisionsByNode(
  items: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph,
): Map<string, DecisionItem[]> {
  const planIdsByQuestionId = new Map<string, string[]>()
  for (const card of cards.filter(({ kind }) => kind === "plan")) {
    for (const { question } of card.openQuestions) {
      planIdsByQuestionId.set(question.id, [...(planIdsByQuestionId.get(question.id) ?? []), card.id])
    }
  }
  const nodeIdsOf = (item: DecisionItem): readonly string[] => {
    if (item.kind === "planApproval") return [item.planId]
    return planIdsByQuestionId.get(item.line.question.id) ?? []
  }

  const workIds = new Set(work.nodes.map((node) => node.id))
  const itemsByNodeId = new Map<string, DecisionItem[]>()
  for (const item of items) {
    for (const nodeId of nodeIdsOf(item)) {
      if (workIds.has(nodeId)) itemsByNodeId.set(nodeId, [...(itemsByNodeId.get(nodeId) ?? []), item])
    }
  }
  return itemsByNodeId
}

/** The letters of the options a question lists as `(a) … (b) …`, in order from `a`; [] for fewer than two. */
export function answerOptions(text: string): string[] {
  const listed = [...text.matchAll(/(?:^|\s)\(([a-h])\)\s/g)].map((match) => match[1])
  const letters: string[] = []
  for (const letter of listed) {
    const expected = String.fromCharCode("a".charCodeAt(0) + letters.length)
    if (letter === expected) letters.push(letter)
  }
  return letters.length >= 2 ? letters : []
}
