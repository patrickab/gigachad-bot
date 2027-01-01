// Tests of the inbox of open decisions: its rows, how each kind is answered and what an answered one shows.
import { afterEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"

import { DecideInbox } from "../DecideInbox"
import { answerOptions, decisionItems, type DecisionItem } from "../decideInbox"
import type { IdeaCard, OverviewCard, PlanCard, QuestionLine, SpecificationLine } from "../brainstormOverview"
import { NEEDS_YOU_LOOK } from "../brainstormOverview"
import { LOOK_BY_STATUS } from "../planStatus"
import type { BrainstormData } from "../useBrainstorm"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const BRAINSTORM: BrainstormData = { brainstorm: null, readError: null, isReadOnly: false, isMissing: false, add: vi.fn(async () => {}), edit: vi.fn(), purge: vi.fn(), stop: vi.fn(), loadPlan: vi.fn() }
const QUESTION_LINE: QuestionLine = {
  question: { id: "q1", seq: 1, at: new Date().toISOString(), by: "user", title: "Which branch?", text: "(a) main (b) dev" },
  answers: [], ideaIds: ["i1"],
}
const QUESTION: DecisionItem = {
  kind: "brainstormQuestion", id: "question:q1", line: QUESTION_LINE, title: "Which branch?", context: "Idea",
  at: QUESTION_LINE.question.at, text: "(a) main (b) dev",
}
function Inbox({ expandedId }: { expandedId: string | null }) {
  return <DecideInbox items={[QUESTION]} brainstorm={BRAINSTORM} expandedId={expandedId} onToggle={vi.fn()} onOpenPlan={vi.fn()} />
}

afterEach(() => {
  vi.mocked(BRAINSTORM.add).mockClear()
})

describe("DecideInbox", () => {
  it("shows a collapsed row, and once expanded records a chosen option with the draft as the question's answer", async () => {
    const { rerender } = render(<Inbox expandedId={null} />)
    const row = screen.getByRole("button", { name: /Which branch\?/ })
    expect(row).toHaveAttribute("aria-expanded", "false")
    expect(row).toHaveTextContent("Idea")
    expect(screen.getByRole("img", { name: "question" })).toBeInTheDocument()
    expect(screen.queryByRole("textbox", { name: "Answer" })).toBeNull()

    rerender(<Inbox expandedId="question:q1" />)
    fireEvent.change(screen.getByRole("textbox", { name: "Answer" }), { target: { value: "  keep it short " } })
    fireEvent.click(screen.getByRole("button", { name: "(b)" }))
    await waitFor(() => expect(BRAINSTORM.add).toHaveBeenCalledWith("decision", { title: "(b) keep it short", text: "", from: ["q1", "i1"] }))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Answer" })).toHaveValue(""))
  })
})

it("offers no answer to a question where the factory would refuse it", () => {
  render(<DecideInbox items={[QUESTION]} brainstorm={{ ...BRAINSTORM, isReadOnly: true }} expandedId="question:q1" onToggle={vi.fn()} onOpenPlan={vi.fn()} />)
  expect(screen.queryByRole("textbox")).toBeNull()
  expect(screen.getByText(/Send a first message/)).toBeInTheDocument()
})

const questionLine = (id: string, at: string): QuestionLine =>
  ({ question: { id, seq: 1, at, by: "user", title: `Title ${id}`, text: `Text ${id}` }, answers: [], ideaIds: [] })
const ideaCard = (title: string, openQuestions: QuestionLine[]): OverviewCard =>
  ({ kind: "idea", id: title, title, look: NEEDS_YOU_LOOK, openQuestions } satisfies Partial<IdeaCard>) as IdeaCard
const planCard = (title: string, fields: Partial<PlanCard>): OverviewCard => ({
  kind: "plan", id: title, title, look: NEEDS_YOU_LOOK, openQuestions: [], isApproved: false, hasStarted: false, isCancelled: false,
  ideas: [], specifications: [{ specification: { id: "s1", seq: 1, at: "", by: "user", title: "feat: one" } } as SpecificationLine],
  plan: { id: title, seq: 1, at: "2026-01-01T00:00:00Z", by: "user" }, ...fields,
} satisfies Partial<PlanCard>) as PlanCard

describe("decisionItems", () => {
  it("lists a question several cards hold once, naming its holders, ideas first", () => {
    const shared = questionLine("q1", "2026-01-02T00:00:00Z")
    const items = decisionItems([planCard("plan-a", { openQuestions: [shared], isApproved: true }), ideaCard("Idea A", [shared])])
    expect(items.map(({ id, context }) => ({ id, context }))).toEqual([{ id: "question:q1", context: "Idea A, plan-a" }])
  })

  it("lists open brainstorm questions and plan approvals, and leaves out what does not wait on the owner", () => {
    const parkedIdea = { ...ideaCard("Parked", [questionLine("q-parked", "2026-01-01T00:00:00Z")]), look: LOOK_BY_STATUS.waiting } as OverviewCard
    const cards = [
      parkedIdea,
      ideaCard("Idea", [questionLine("q-open", "2026-01-01T00:00:00Z")]),
      planCard("unapproved", {}),
      planCard("approved", { isApproved: true }),
      planCard("empty", { specifications: [] }),
      planCard("cancelled", { isCancelled: true }),
      planCard("parked", { isParked: true, look: LOOK_BY_STATUS.waiting }),
    ]
    const items = decisionItems(cards)
    expect(items.map(({ kind, id, title, context }) => ({ kind, id, title, context }))).toEqual([
      { kind: "brainstormQuestion", id: "question:q-open", title: "Title q-open", context: "Idea" },
      { kind: "planApproval", id: "plan:unapproved", title: "unapproved", context: "" },
    ])
  })

  it("orders by kind, most blocking first, then oldest first", () => {
    const cards = [ideaCard("Idea", [questionLine("q-new", "2026-01-03T00:00:00Z"), questionLine("q-old", "2026-01-01T00:00:00Z")]), planCard("plan", {})]
    expect(decisionItems(cards).map((item) => item.id)).toEqual([
      "question:q-old", "question:q-new", "plan:plan",
    ])
  })
})

describe("answerOptions", () => {
  it.each([
    ["(a) keep it (b) drop it", ["a", "b"]],
    ["Pick one:\n(a) main\n(b) dev\n(c) both", ["a", "b", "c"]],
    ["only (a) one", []],
    ["(b) starts late (c) here", []],
    ["no options", []],
  ])("%j -> %j", (text, letters) => {
    expect(answerOptions(text)).toEqual(letters)
  })
})
