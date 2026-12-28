// The Brainstorm panel's documents (contract brainstorm-document): one idea's or plan's page, derived from the sections
// `brainstormOverview` returns; pure, no React, nothing stored but the panel's open `DocumentTarget`.
// - A plan's page folds its chain groups into one Questions, one Decisions and one Builds on list; each record once
// - Records are the overview's own objects: one reaching two documents is the same log item in both
// - A tab is OVERVIEW_TAB or one of the plan's specification ids; an unknown tab resolves to OVERVIEW_TAB
// - Headings are the one home of what a tab shows: empty sections get none, a specification's text fields always do
import type { BrainstormDecision, BrainstormSpecification } from "@/lib/domain/brainstorm"
import type { IdeaCard, OverviewSection, PlanCard, QuestionLine } from "./brainstormOverview"

export const OVERVIEW_TAB = "overview"
/** OVERVIEW_TAB or a specification's record id. */
export type DocumentTab = string
/** What the panel shows instead of the list: the document of card `documentId` on tab `tab`. */
export interface DocumentTarget {
  documentId: string
  tab: DocumentTab
  /** The document, by default, or the tree or graph of its plan's work. */
  view?: DocumentView
}
export type DocumentView = "details" | "work"

/** A specification of another plan in this plan's chain; planId: the card id of the plan with its plan_name, null when none. */
export interface BuiltOnLine { specification: BrainstormSpecification; planId: string | null }

export interface PlanDocument {
  kind: "plan"
  card: PlanCard
  /** Open first, then answered; the card's own questions, then its chain groups' questions not among them; each question id once. */
  questions: QuestionLine[]
  /** Every chain group's decisions, then the card's factoryDecisions; each decision id once. */
  decisions: BrainstormDecision[]
  /** Every chain group's specifications (other plans'), each once. */
  builtOn: BuiltOnLine[]
}
export interface IdeaDocument { kind: "idea"; card: IdeaCard }
export type BrainstormDocument = PlanDocument | IdeaDocument

export type DocumentSectionKey =
  | "ideas" | "questions" | "openQuestions" | "answeredQuestions" | "decisions" | "builtOn" | "points" | "feedback"
  | "specifications" | "plans" | "tasks" | "work" | "today" | "requirements" | "constraints"
/** One heading of a tab, in page order: `key` names the section and the outline's jump target, `title` its text. */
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
  const chainQuestions = card.chain.flatMap((group) => group.questions)
  const allQuestions = [...card.openQuestions, ...card.answeredQuestions, ...chainQuestions]
  const isOpen = (line: QuestionLine) => line.answers.length === 0
  const orderedQuestions = [...allQuestions.filter(isOpen), ...allQuestions.filter((line) => !isOpen(line))]
  const chainDecisions = card.chain.flatMap((group) => group.decisions)
  const chainSpecifications = uniqueById(card.chain.flatMap((group) => group.specifications), (specification) => specification.id)
  return {
    kind: "plan",
    card,
    questions: uniqueById(orderedQuestions, (line) => line.question.id),
    decisions: uniqueById([...chainDecisions, ...card.factoryDecisions], (decision) => decision.id),
    builtOn: chainSpecifications.map((specification) => ({
      specification, planId: planIdByName.get(specification.plan_name ?? "") ?? null,
    })),
  }
}

/** The document of the card with id `documentId` in any section; null when no section holds it. */
export function documentOf(sections: readonly OverviewSection[], documentId: string): BrainstormDocument | null {
  const cards = sections.flatMap((section) => section.cards)
  const card = cards.find((candidate) => candidate.id === documentId)
  if (card === undefined) return null
  if (card.kind === "idea") return { kind: "idea", card }
  const planIdByName = new Map(cards.flatMap((candidate) => (candidate.kind === "plan" ? [[candidate.title, candidate.id] as const] : [])))
  return planDocument(card, planIdByName)
}

/** `tab` when the document has it (a plan's OVERVIEW_TAB or one of its specification ids), else OVERVIEW_TAB. An idea has only OVERVIEW_TAB. */
export function resolvedTab(document: BrainstormDocument, tab: DocumentTab): DocumentTab {
  if (document.kind === "idea") return OVERVIEW_TAB
  const isSpecificationTab = document.card.specifications.some((line) => line.specification.id === tab)
  return isSpecificationTab ? tab : OVERVIEW_TAB
}

/** The headings whose content is non-empty, in the given order. */
const presentHeadings = (candidates: readonly [DocumentHeading, readonly unknown[]][]): DocumentHeading[] =>
  candidates.flatMap(([heading, content]) => (content.length > 0 ? [heading] : []))

function planOverviewHeadings(document: PlanDocument): DocumentHeading[] {
  const { card } = document
  return presentHeadings([
    [{ key: "ideas", title: "Comes from" }, card.ideas],
    [{ key: "questions", title: "Questions" }, document.questions],
    [{ key: "decisions", title: "Decisions" }, document.decisions],
    [{ key: "builtOn", title: "Builds on" }, document.builtOn],
    [{ key: "points", title: "Points" }, card.points],
    [{ key: "feedback", title: "Feedback" }, card.feedback],
    [{ key: "specifications", title: "Specifications" }, card.specifications],
  ])
}

function specificationHeadings(document: PlanDocument, specificationId: string): DocumentHeading[] {
  const line = document.card.specifications.find((candidate) => candidate.specification.id === specificationId)
  return [
    ...presentHeadings([[{ key: "work", title: "Work" }, line?.waves ?? []]]),
    { key: "today", title: "Today" },
    { key: "requirements", title: "What must hold" },
    { key: "constraints", title: "Limits" },
  ]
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

/** The headings of `resolvedTab(document, tab)`; a section without content gets none, except a specification's three text fields. */
export function documentHeadings(document: BrainstormDocument, tab: DocumentTab): DocumentHeading[] {
  if (document.kind === "idea") return ideaHeadings(document.card)
  const shownTab = resolvedTab(document, tab)
  return shownTab === OVERVIEW_TAB ? planOverviewHeadings(document) : specificationHeadings(document, shownTab)
}
