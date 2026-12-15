// Tests of the fast-lane cards' placement: section per state, the 7-day window, order, and tasks shown elsewhere.
import { describe, expect, it } from "vitest"
import type { FactoryListedTask } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { CAPTURED_TASKS_LIST } from "../../../lib/domain/__tests__/tasksListCaptured"
import { fastLaneSections } from "../fastLaneCards"

const NOW_MS = Date.parse("2026-12-16T12:00:00.000Z")
const DAY_MS = 24 * 60 * 60 * 1000
const [RUNNING, DONE] = CAPTURED_TASKS_LIST.tasks
const NONE = new Set<string>()

const parsed = parseFactoryAnswer("tasks.list", CAPTURED_TASKS_LIST)
if (!parsed.ok) throw new Error(parsed.problem)
const [running, done, waveTask] = parsed.answer.tasks

/** The captured running fast-lane task with `fields` changed, last changed `ageDays` before now. */
const task = (id: string, fields: Partial<FactoryListedTask>, ageDays = 0): FactoryListedTask =>
  ({ ...running, id, at: new Date(NOW_MS - ageDays * DAY_MS).toISOString(), ...fields })
const placement = (candidate: FactoryListedTask) => {
  const { building, landed } = fastLaneSections([candidate], NOW_MS, NONE)
  return { building: building.map((card) => card.id), landed: landed.map((card) => card.id) }
}

describe("fastLaneSections", () => {
  it("parses the captured tasks.list", () => {
    expect(parsed.ok).toBe(true)
    expect(RUNNING.wave).toBeNull()
    expect(DONE.merged).not.toBeNull()
  })

  it.each([
    ["running", { state: "running" as const }, "building", "running"],
    ["waiting_answer", { state: "waiting_answer" as const, question: "Which one?" }, "building", "waiting answer"],
    ["merging", { state: "merging" as const }, "building", "merging"],
    ["blocked", { state: "blocked" as const }, "building", "blocked"],
    ["cancelled", { state: "cancelled" as const }, "building", "cancelled"],
    ["interrupted", { state: "running" as const, interrupted: true, running: false }, "building", "interrupted"],
    ["not yet started", { state: null }, "building", "starting"],
    ["done and merged", { state: "done" as const, merged: "abc" }, "landed", "done"],
    ["done without a merge", { state: "done" as const, merged: null }, "building", "done"],
  ])("places a %s task in %s, showing its state", (_name, fields, section, stateLabel) => {
    const candidate = task("t1", fields)
    const { building, landed } = fastLaneSections([candidate], NOW_MS, NONE)
    expect(placement(candidate)).toEqual({ building: section === "building" ? ["t1"] : [], landed: section === "landed" ? ["t1"] : [] })
    expect([...building, ...landed][0].stateLabel).toBe(stateLabel)
  })

  it("shows the question of a waiting task only", () => {
    const [waiting] = fastLaneSections([task("t1", { state: "waiting_answer", question: "Which one?" })], NOW_MS, NONE).building
    const [working] = fastLaneSections([task("t2", { question: "stale" })], NOW_MS, NONE).building
    expect([waiting.question, working.question]).toEqual(["Which one?", null])
  })

  it("takes title, cost, tier and coder handle from the task", () => {
    const { landed } = fastLaneSections([done], NOW_MS - 14 * DAY_MS, NONE)
    expect(landed[0]).toMatchObject({ title: done.title, cost: done.usage?.cost, agent: { handle: done.contextHandles.coder, tier: "big", name: "claude-opus-5-5" } })
  })

  it("leaves out tasks of a wave", () => {
    expect(placement({ ...waveTask, at: new Date(NOW_MS).toISOString() })).toEqual({ building: [], landed: [] })
  })

  it("hides finished tasks older than 7 days and keeps active ones whatever their age", () => {
    const old = 8
    expect(placement(task("landed", { state: "done", merged: "abc" }, old)).landed).toEqual([])
    expect(placement(task("cancelled", { state: "cancelled" }, old)).building).toEqual([])
    expect(placement(task("landed", { state: "done", merged: "abc" }, 6)).landed).toEqual(["landed"])
    expect(placement(task("blocked", { state: "blocked" }, old)).building).toEqual(["blocked"])
    expect(placement(task("interrupted", { state: "running", interrupted: true }, old)).building).toEqual(["interrupted"])
  })

  it("lists the newest change first", () => {
    const { landed } = fastLaneSections([
      task("older", { state: "done", merged: "a" }, 3), task("newest", { state: "done", merged: "b" }, 1), task("oldest", { state: "done", merged: "c" }, 5),
    ], NOW_MS, NONE)
    expect(landed.map((card) => card.id)).toEqual(["newest", "older", "oldest"])
  })

  it("gives no card to a task another card shows as a task line", () => {
    const tasks = [task("shown", {}), task("alone", {})]
    expect(fastLaneSections(tasks, NOW_MS, new Set(["shown"])).building.map((card) => card.id)).toEqual(["alone"])
  })
})
