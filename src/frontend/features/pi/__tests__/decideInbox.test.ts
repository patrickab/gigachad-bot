// Tests of the Decide inbox's items: which kinds come from which source, each once, in blocking-then-age order; option letters.
import { describe, expect, it } from "vitest"
import type { FactoryListedTask } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { CAPTURED_TASKS_LIST } from "../../../lib/domain/__tests__/tasksListCaptured"
import type { IdeaCard, OverviewCard, PlanCard, QuestionLine, SpecificationLine } from "../brainstormOverview"
import { answerOptions, decisionItems, type SessionWave } from "../decideInbox"

const parsed = parseFactoryAnswer("tasks.list", CAPTURED_TASKS_LIST)
if (!parsed.ok) throw new Error(parsed.problem)
const [running] = parsed.answer.tasks

const task = (id: string, fields: Partial<FactoryListedTask>): FactoryListedTask => ({ ...running, id, ...fields })
const questionLine = (id: string, at: string): QuestionLine =>
  ({ question: { id, seq: 1, at, by: "user", title: `Title ${id}`, text: `Text ${id}` }, answers: [], ideaIds: [] })
const ideaCard = (title: string, openQuestions: QuestionLine[]): OverviewCard =>
  ({ kind: "idea", id: title, title, dot: "needsYou", openQuestions } satisfies Partial<IdeaCard>) as IdeaCard
const planCard = (title: string, fields: Partial<PlanCard>): OverviewCard => ({
  kind: "plan", id: title, title, dot: "needsYou", openQuestions: [], isApproved: false, hasStarted: false, isCancelled: false,
  ideas: [], specifications: [{ specification: { id: "s1", seq: 1, at: "", by: "user", title: "feat: one" } } as SpecificationLine],
  plan: { id: title, seq: 1, at: "2026-01-01T00:00:00Z", by: "user" }, ...fields,
} satisfies Partial<PlanCard>) as PlanCard

const WAVES: SessionWave[] = [{ id: "w-open", tag: "m1/w1", stage: "building" }, { id: "w-done", tag: "m1/w0", stage: "merged" }]

describe("decisionItems", () => {
  it("lists a question several cards hold once, naming its holders, ideas first", () => {
    const shared = questionLine("q1", "2026-01-02T00:00:00Z")
    const items = decisionItems([planCard("plan-a", { openQuestions: [shared], isApproved: true }), ideaCard("Idea A", [shared])], [], [])
    expect(items.map(({ id, context }) => ({ id, context }))).toEqual([{ id: "question:q1", context: "Idea A, plan-a" }])
  })

  it("takes each kind from its source and leaves out what does not wait on the owner", () => {
    const parkedIdea = { ...ideaCard("Parked", [questionLine("q-parked", "2026-01-01T00:00:00Z")]), dot: "notYet" } as OverviewCard
    const tasks = [
      task("asks-fast", { state: "waiting_answer", wave: null, question: "## Which branch?\n(a) main (b) dev" }),
      task("asks-wave", { state: "waiting_answer", wave: "w-open", question: "Which file?" }),
      task("asks-ended-wave", { state: "waiting_answer", wave: "w-done", question: "Old?" }),
      task("asks-foreign-wave", { state: "waiting_answer", wave: "w-other", question: "Theirs?" }),
      task("blocked-fast", { state: "blocked", wave: null, reason: "gates" }),
      task("blocked-wave", { state: "blocked", wave: "w-open" }),
      task("interrupted", { state: "running", interrupted: true, wave: null }),
      task("runs", { state: "running", wave: null }),
    ]
    const cards = [
      parkedIdea,
      planCard("unapproved", {}),
      planCard("approved", { isApproved: true }),
      planCard("empty", { specifications: [] }),
      planCard("cancelled", { isCancelled: true }),
    ]
    const items = decisionItems(cards, tasks, WAVES)
    expect(items.map(({ kind, id, title, context }) => ({ kind, id, title, context }))).toEqual([
      { kind: "coderQuestion", id: "task:asks-fast", title: "Which branch?", context: "fast lane" },
      { kind: "coderQuestion", id: "task:asks-wave", title: "Which file?", context: "m1/w1" },
      { kind: "blockedTask", id: "task:blocked-fast", title: running.title, context: "fast lane" },
      { kind: "blockedTask", id: "task:interrupted", title: running.title, context: "fast lane" },
      { kind: "planApproval", id: "plan:unapproved", title: "unapproved", context: "plan" },
    ])
    expect(items[2].text).toBe("Blocked: gates.")
  })

  it("orders by kind, most blocking first, then oldest first", () => {
    const cards = [ideaCard("Idea", [questionLine("q-new", "2026-01-03T00:00:00Z"), questionLine("q-old", "2026-01-01T00:00:00Z")]), planCard("plan", {})]
    const tasks = [
      task("blocked", { state: "blocked", wave: null, at: "2026-01-01T00:00:00Z" }),
      task("asks-new", { state: "waiting_answer", wave: null, question: "New?", at: "2026-01-05T00:00:00Z" }),
      task("asks-old", { state: "waiting_answer", wave: null, question: "Old?", at: "2026-01-04T00:00:00Z" }),
    ]
    expect(decisionItems(cards, tasks, []).map((item) => item.id)).toEqual([
      "task:asks-old", "task:asks-new", "task:blocked", "question:q-old", "question:q-new", "plan:plan",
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
