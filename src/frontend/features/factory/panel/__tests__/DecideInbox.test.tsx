// Tests of the Decide inbox. Its items: only what needs the owner, each once, in blocking-then-age order. Its rows: collapsed by default, expanding to a brainstorm question whose one-click option records the
// answer, and a structured ask's three layers and three answer paths.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { Ask } from "@/lib/domain/decisions"

const api = vi.hoisted(() => ({ answerAsk: vi.fn() }))
vi.mock("@/lib/client/api", () => ({ ...api, ApiError: class extends Error {} }))

import { DecideInbox } from "../DecideInbox"
import { answerOptions, decisionItems, type DecisionItem } from "../decideInbox"
import type { IdeaCard, OverviewCard, PlanCard, QuestionLine, SpecificationLine } from "../brainstormOverview"
import type { BrainstormData } from "../useBrainstorm"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

const BRAINSTORM: BrainstormData = { brainstorm: null, readError: null, isReadOnly: false, isMissing: false, add: vi.fn(async () => {}), edit: vi.fn(), purge: vi.fn(), loadPlan: vi.fn() }
const QUESTION_LINE: QuestionLine = {
  question: { id: "q1", seq: 1, at: new Date().toISOString(), by: "user", title: "Which branch?", text: "(a) main (b) dev" },
  answers: [], ideaIds: ["i1"],
}
const QUESTION: DecisionItem = {
  kind: "brainstormQuestion", id: "question:q1", line: QUESTION_LINE, title: "Which branch?", context: "Idea",
  at: QUESTION_LINE.question.at, text: "(a) main (b) dev",
}
const ASK: Ask = {
  id: "ask-1", at: new Date().toISOString(), question: "Which store?", problem: "The **store** is undecided.",
  implications: "It shapes the schema.",
  options: [
    { label: "SQLite", implications: "One file.", recommended: false },
    { label: "PostgreSQL", implications: "Shared server.", recommended: true },
    { label: "Files", implications: "No queries.", recommended: false },
  ],
  default: "PostgreSQL", asker: { session: null, wave: null, task: "t2" }, answer: null, delivery: null, deliveryError: null,
}
const [ASK_ITEM] = decisionItems([], [ASK])
const answered = (fields: Partial<Ask>): Ask => ({ ...ASK, answer: { option: 1, text: "PostgreSQL", at: ASK.at }, delivery: "sent", ...fields })

function Inbox({ items = [QUESTION], expandedId, onAskAnswered = vi.fn() }: {
  items?: DecisionItem[]
  expandedId: string | null
  onAskAnswered?: () => void
}) {
  return <DecideInbox items={items} brainstorm={BRAINSTORM} expandedId={expandedId} onToggle={vi.fn()} onOpenPlan={vi.fn()}
    onAskAnswered={onAskAnswered} />
}

afterEach(() => {
  cleanup()
  vi.mocked(BRAINSTORM.add).mockClear()
  api.answerAsk.mockReset()
})

describe("DecideInbox", () => {
  it("shows a collapsed row, and once expanded records a chosen option with the draft as the question's answer", async () => {
    const { rerender } = render(<Inbox expandedId={null} />)
    const row = screen.getByRole("button", { name: /Which branch\?/ })
    expect(row).toHaveAttribute("aria-expanded", "false")
    expect(row).toHaveTextContent("Idea")
    expect(screen.getByRole("img", { name: "brainstorm question" })).toBeInTheDocument()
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

describe("DecideInbox structured ask", () => {
  it("shows the question and recommended option collapsed, then problem, implications, options and default expanded", () => {
    const { rerender } = render(<Inbox items={[ASK_ITEM]} expandedId={null} />)
    const row = screen.getByRole("button", { name: /Which store\?/ })
    expect(row).toHaveTextContent("PostgreSQL")
    expect(screen.getByRole("img", { name: "structured ask" })).toBeInTheDocument()
    expect(screen.queryByText("One file.")).toBeNull()

    rerender(<Inbox items={[ASK_ITEM]} expandedId={ASK_ITEM.id} />)
    expect(screen.getByText("store")).toBeInTheDocument()
    expect(screen.getByText("It shapes the schema.")).toBeInTheDocument()
    for (const implications of ["One file.", "Shared server.", "No queries."]) expect(screen.getByText(implications)).toBeInTheDocument()
    const recommendedOption = screen.getByRole("button", { name: "Accept PostgreSQL" }).closest("li")
    expect(recommendedOption).toHaveTextContent("recommended")
    expect(screen.getByRole("button", { name: "Choose SQLite" }).closest("li")).not.toHaveTextContent("recommended")
    expect(screen.getByText("If unanswered: PostgreSQL")).toBeInTheDocument()
  })

  it.each([
    ["accepting the recommendation", () => fireEvent.click(screen.getByRole("button", { name: "Accept PostgreSQL" })), { option: 1 }],
    ["choosing another option", () => fireEvent.click(screen.getByRole("button", { name: "Choose Files" })), { option: 2 }],
    ["an edited own answer", () => {
      const field = screen.getByRole("textbox", { name: "Own answer" })
      expect(field).toHaveValue("PostgreSQL")
      fireEvent.change(field, { target: { value: "PostgreSQL, but a separate schema" } })
      fireEvent.click(screen.getByRole("button", { name: "Send own answer" }))
    }, { text: "PostgreSQL, but a separate schema" }],
  ])("answers by %s", async (_path, answer, body) => {
    api.answerAsk.mockResolvedValue(answered({}))
    const onAskAnswered = vi.fn()
    render(<Inbox items={[ASK_ITEM]} expandedId={ASK_ITEM.id} onAskAnswered={onAskAnswered} />)
    answer()
    await waitFor(() => expect(onAskAnswered).toHaveBeenCalled())
    expect(api.answerAsk).toHaveBeenCalledWith("ask-1", body)
  })

  it("shows a failed delivery's error in the row", async () => {
    api.answerAsk.mockResolvedValue(answered({ delivery: "failed", deliveryError: "genai-host unreachable" }))
    const onAskAnswered = vi.fn()
    render(<Inbox items={[ASK_ITEM]} expandedId={ASK_ITEM.id} onAskAnswered={onAskAnswered} />)
    fireEvent.click(screen.getByRole("button", { name: "Accept PostgreSQL" }))
    expect(await screen.findByText(/genai-host unreachable/)).toBeInTheDocument()
    expect(onAskAnswered).not.toHaveBeenCalled()
  })

  it("shows a refused answer's message in the row", async () => {
    api.answerAsk.mockRejectedValue(new Error("already answered"))
    render(<Inbox items={[ASK_ITEM]} expandedId={ASK_ITEM.id} />)
    fireEvent.click(screen.getByRole("button", { name: "Choose SQLite" }))
    expect(await screen.findByText("already answered")).toBeInTheDocument()
  })
})

const questionLine = (id: string, at: string): QuestionLine =>
  ({ question: { id, seq: 1, at, by: "user", title: `Title ${id}`, text: `Text ${id}` }, answers: [], ideaIds: [] })
const ideaCard = (title: string, openQuestions: QuestionLine[]): OverviewCard =>
  ({ kind: "idea", id: title, title, dot: "needsYou", openQuestions } satisfies Partial<IdeaCard>) as IdeaCard
const planCard = (title: string, fields: Partial<PlanCard>): OverviewCard => ({
  kind: "plan", id: title, title, dot: "needsYou", openQuestions: [], isApproved: false, hasStarted: false, isCancelled: false,
  ideas: [], specifications: [{ specification: { id: "s1", seq: 1, at: "", by: "user", title: "feat: one" } } as SpecificationLine],
  plan: { id: title, seq: 1, at: "2026-01-01T00:00:00Z", by: "user" }, ...fields,
} satisfies Partial<PlanCard>) as PlanCard

const ask = (id: string, at: string): Ask => ({
  id, at, question: `Question ${id}?`, problem: "Problem.", implications: "Implications.",
  options: [
    { label: "Keep", implications: "Stays.", recommended: false },
    { label: `Drop ${id}`, implications: "Goes.", recommended: true },
  ],
  default: null, asker: { session: null, wave: null, task: "t1" }, answer: null, delivery: null, deliveryError: null,
})

describe("decisionItems", () => {
  it("lists a question several cards hold once, naming its holders, ideas first", () => {
    const shared = questionLine("q1", "2026-01-02T00:00:00Z")
    const items = decisionItems([planCard("plan-a", { openQuestions: [shared], isApproved: true }), ideaCard("Idea A", [shared])])
    expect(items.map(({ id, context }) => ({ id, context }))).toEqual([{ id: "question:q1", context: "Idea A, plan-a" }])
  })

  it("lists asks, open brainstorm questions and plan approvals, and leaves out what does not wait on the owner", () => {
    const parkedIdea = { ...ideaCard("Parked", [questionLine("q-parked", "2026-01-01T00:00:00Z")]), dot: "notYet" } as OverviewCard
    const cards = [
      parkedIdea,
      ideaCard("Idea", [questionLine("q-open", "2026-01-01T00:00:00Z")]),
      planCard("unapproved", {}),
      planCard("approved", { isApproved: true }),
      planCard("empty", { specifications: [] }),
      planCard("cancelled", { isCancelled: true }),
      planCard("parked", { isParked: true, dot: "notYet" }),
    ]
    const items = decisionItems(cards, [ask("a1", "2026-01-05T00:00:00Z")])
    expect(items.map(({ kind, id, title, context }) => ({ kind, id, title, context }))).toEqual([
      { kind: "structuredAsk", id: "ask:a1", title: "Question a1?", context: "→ Drop a1" },
      { kind: "brainstormQuestion", id: "question:q-open", title: "Title q-open", context: "Idea" },
      { kind: "planApproval", id: "plan:unapproved", title: "unapproved", context: "plan" },
    ])
  })

  it("orders by kind, most blocking first, then oldest first, with the question and recommended option as an ask's row", () => {
    const cards = [ideaCard("Idea", [questionLine("q-new", "2026-01-03T00:00:00Z"), questionLine("q-old", "2026-01-01T00:00:00Z")]), planCard("plan", {})]
    const asks = [ask("a-new", "2026-01-09T00:00:00Z"), ask("a-old", "2026-01-08T00:00:00Z")]
    expect(decisionItems(cards, asks).map((item) => item.id)).toEqual([
      "ask:a-old", "ask:a-new", "question:q-old", "question:q-new", "plan:plan",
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
