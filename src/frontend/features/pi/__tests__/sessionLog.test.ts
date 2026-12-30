import { expect, it } from "vitest"
import type { PlanCard } from "@/features/factory/panel/brainstormOverview"
import type { SessionDecision, SessionLogEntry } from "@/lib/domain/threads"
import { answerChip, logDays, stagedAnswer } from "../session-page/sessionLog"

const REPORTED_AT = "2026-01-02T10:00:00Z"
const BEFORE = "2026-01-02T09:00:00Z"
const AFTER = "2026-01-02T11:00:00Z"
const decision = (code: string, fields: Partial<SessionDecision> = {}): SessionDecision =>
  ({ code, question: "Ship it?", background: "Tests pass.", options: ["Yes", "No"], recommendation: "", about: "", askedAt: BEFORE, answer: "", answeredAt: null, ...fields })
const report = (fields: Partial<SessionLogEntry> = {}): SessionLogEntry => ({ at: REPORTED_AT, status: "Built", done: "- it", answeredAt: null, ...fields })

it("the log merges reports, answers and landings by day, newest first, without what is open or did nothing", () => {
  const landing = { at: "2026-01-02T12:00:00Z", repo: "/r", title: "feat: x", text: "", commit: null, wave: null }
  const days = logDays([report({ at: "2026-01-04T10:00:00Z" }), report({ done: "" }), report()], [decision("D1", { answeredAt: AFTER }), decision("D2")], [landing])

  expect(days.map(({ events }) => events.map(({ kind }) => kind))).toEqual([["report"], ["landing", "decision", "report"]])
})

it("a picked option is found again among the composer's chips, never that of a decision with a similar code", () => {
  const chip = { id: "1", ...answerChip(decision("D11"), 1) }

  expect(chip).toMatchObject({ label: "D11 · O2", text: "D11 Ship it? → O2 No" })
  expect(stagedAnswer(decision("D11"), [chip])).toBe(chip)
  expect(stagedAnswer(decision("D1"), [chip])).toBeUndefined()
})

it("the log lists a plan once all its specifications landed, at the time its work ended", () => {
  const plan = (fields: Partial<PlanCard>) => ({
    hasStarted: true, isBuilding: false, isCancelled: false, landedCount: 2, specifications: [{}, {}],
    tree: { summary: { span: { startedMs: 0, endedMs: Date.parse(AFTER) } } }, ...fields,
  }) as PlanCard
  const days = logDays([report()], [], [], [plan({}), plan({ isBuilding: true, landedCount: 1 }), plan({ isCancelled: true }), plan({ hasStarted: false })])

  expect(days.flatMap(({ events }) => events.map(({ kind }) => kind))).toEqual(["plan", "report"])
})
