// The model of an idea's or plan's document: what it holds and which headings it shows.
import type { BrainstormDecision, BrainstormSpecification } from "@/lib/domain/brainstorm"
import type { IdeaCard, OverviewSection, PlanCard, QuestionLine } from "./brainstormOverview"

/** A specification of another plan, the card `planId`; null when no card has its plan's name. */
export interface BuiltOnLine { specification: BrainstormSpecification; planId: string | null }

export interface PlanDocument {
  kind: "plan"
  card: PlanCard
  /** The plan's own and its chain's, each once, open ones first. */
  questions: QuestionLine[]
  /** The chain's, then the factory's, each once. */
  decisions: BrainstormDecision[]
  builtOn: BuiltOnLine[]
}
export interface IdeaDocument { kind: "idea"; card: IdeaCard }
export type BrainstormDocument = PlanDocument | IdeaDocument

export type DocumentSectionKey =
  | "ideas" | "questions" | "openQuestions" | "answeredQuestions" | "decisions" | "builtOn" | "points" | "feedback"
  | "plans" | "tasks"
export interface DocumentHeading { key: DocumentSectionKey; title: string }

const uniqueById = <T>(items: readonly T[], idOf: (item: T) => string): T[] => {
  const seenIds = new Set<string>()
  return items.filter((item) => {
    const id = idOf(item)
    if (seenIds.has(id)) return false
    seenIds.add(id)
    return true
  })
}

function planDocument(card: PlanCard, planIdByName: ReadonlyMap<string, string>): PlanDocument {
  const { chain } = card
  const allQuestions = [...card.openQuestions, ...card.answeredQuestions, ...chain.questions]
  const isOpen = (line: QuestionLine) => line.answers.length === 0
  const orderedQuestions = [...allQuestions.filter(isOpen), ...allQuestions.filter((line) => !isOpen(line))]
  return {
    kind: "plan",
    card,
    questions: uniqueById(orderedQuestions, (line) => line.question.id),
    decisions: uniqueById([...chain.decisions, ...card.factoryDecisions], (decision) => decision.id),
    builtOn: chain.specifications.map((specification) => ({
      specification, planId: planIdByName.get(specification.plan_name ?? "") ?? null,
    })),
  }
}

/** The document of the card `documentId`; null when no section holds it. */
export function documentOf(sections: readonly OverviewSection[], documentId: string): BrainstormDocument | null {
  const cards = sections.flatMap((section) => section.cards)
  const card = cards.find((candidate) => candidate.id === documentId)
  if (card === undefined) return null
  if (card.kind === "idea") return { kind: "idea", card }
  const planIdByName = new Map(cards.flatMap((candidate) => (candidate.kind === "plan" ? [[candidate.title, candidate.id] as const] : [])))
  return planDocument(card, planIdByName)
}

/** The headings with content. */
const presentHeadings = (candidates: readonly [DocumentHeading, readonly unknown[]][]): DocumentHeading[] =>
  candidates.flatMap(([heading, content]) => (content.length > 0 ? [heading] : []))

/** `more` is what a reader seldom needs. */
export interface DocumentHeadings { main: DocumentHeading[]; more: DocumentHeading[] }

/** Once a plan started, how it came about matters less than how it goes: only its ideas and open questions stay in front. */
function planHeadings(document: PlanDocument): DocumentHeadings {
  const { card } = document
  const ideas = presentHeadings([[{ key: "ideas", title: "Comes from" }, card.ideas]])
  const questions = presentHeadings([[{ key: "questions", title: "Questions" }, document.questions]])
  const reasons = presentHeadings([
    [{ key: "decisions", title: "Decisions" }, document.decisions],
    [{ key: "builtOn", title: "Builds on" }, document.builtOn],
  ])
  const findings = presentHeadings([
    [{ key: "points", title: "Points" }, card.points],
    [{ key: "feedback", title: "Feedback" }, card.feedback],
  ])
  if (!card.hasStarted) return { main: [...ideas, ...questions, ...reasons], more: findings }
  const hasOpenQuestion = document.questions.some((line) => line.answers.length === 0)
  return hasOpenQuestion
    ? { main: [...ideas, ...questions], more: [...reasons, ...findings] }
    : { main: ideas, more: [...questions, ...reasons, ...findings] }
}

function ideaHeadings(card: IdeaCard): DocumentHeading[] {
  return presentHeadings([
    [{ key: "openQuestions", title: "Open questions" }, card.openQuestions],
    [{ key: "answeredQuestions", title: "Answered questions" }, card.answeredQuestions],
    [{ key: "decisions", title: "Decisions" }, card.decisions],
    [{ key: "plans", title: "Plans" }, card.plans],
    [{ key: "tasks", title: "Tasks" }, card.tasks],
  ])
}

/** The headings in page order; a section without content gets none. */
export const documentHeadings = (document: BrainstormDocument): DocumentHeadings =>
  document.kind === "idea" ? { main: ideaHeadings(document.card), more: [] } : planHeadings(document)
