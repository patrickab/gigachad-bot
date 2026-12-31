import { expect, it } from "vitest"
import type { PlanCard } from "@/features/factory/panel/brainstormOverview"
import type { SessionDecision } from "@/lib/domain/threads"
import { answerChip, landedWork, stagedAnswer } from "../session-page/sessionLog"

const BEFORE = "2026-01-02T09:00:00Z"
const AFTER = "2026-01-02T11:00:00Z"
const decision = (code: string, fields: Partial<SessionDecision> = {}): SessionDecision =>
  ({ code, question: "Ship it?", background: "Tests pass.", options: ["Yes", "No"], recommendation: "", about: "", askedAt: BEFORE, answer: "", answeredAt: null, topic: "", ...fields })

it("a picked option is found again among the composer's chips, never that of a decision with a similar code", () => {
  const chip = { id: "1", ...answerChip(decision("D11"), "O2 No") }

  expect(chip).toMatchObject({ label: "D11 · O2", text: "D11 Ship it? → O2 No" })
  expect(stagedAnswer(decision("D11"), [chip])).toBe(chip)
  expect(stagedAnswer(decision("D1"), [chip])).toBeUndefined()
})

it("a plan counts as landed once all its specifications landed, among the merges by the time its work ended", () => {
  const plan = (fields: Partial<PlanCard>) => ({
    hasStarted: true, isBuilding: false, isCancelled: false, landedCount: 2, specifications: [{}, {}],
    tree: { summary: { span: { startedMs: 0, endedMs: Date.parse(AFTER) } } }, ...fields,
  }) as PlanCard
  const landing = { at: BEFORE, repo: "/r", title: "feat: x", text: "", commit: null, wave: null }
  const landed = landedWork([landing], [plan({}), plan({ isBuilding: true, landedCount: 1 }), plan({ isCancelled: true }), plan({ hasStarted: false })])

  expect(landed.map(({ kind }) => kind)).toEqual(["plan", "landing"])
})
