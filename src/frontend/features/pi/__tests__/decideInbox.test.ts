// Tests of the Decide inbox's items: only what needs the owner (asks, brainstorm questions, plan approvals), each once, in
// blocking-then-age order; option letters.
import { describe, expect, it } from "vitest"
import type { Ask } from "@/lib/domain/decisions"
import type { IdeaCard, OverviewCard, PlanCard, QuestionLine, SpecificationLine } from "../brainstormOverview"
import { answerOptions, decisionItems } from "../decideInbox"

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
