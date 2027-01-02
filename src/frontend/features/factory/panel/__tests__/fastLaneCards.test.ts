// @vitest-environment node
import { describe, expect, it } from "vitest"
import type { FactoryTask } from "@/lib/domain/factory"
import { taskRow } from "@/lib/domain/__tests__/taskRowSample"
import { fastLaneSections } from "../fastLaneCards"

const NOW_MS = Date.parse("2026-12-16T12:00:00.000Z")
const DAY_MS = 24 * 60 * 60 * 1000
const NONE = new Set<string>()

const task = (id: string, fields: Partial<FactoryTask>, ageDays = 0): FactoryTask =>
  taskRow({ id, at: new Date(NOW_MS - ageDays * DAY_MS).toISOString(), ...fields })
const placement = (candidate: FactoryTask) => {
  const sections = fastLaneSections([candidate], NOW_MS, NONE)
  return Object.entries(sections).flatMap(([key, cards]) => cards.map(() => key))
}

describe("fastLaneSections", () => {
  it.each([
    ["running", { state: "running" as const }, "building", "working"],
    ["waiting_answer", { state: "waiting_answer" as const }, "building", "waiting for supervisor"],
    ["merging", { state: "merging" as const }, "building", "merging"],
    ["blocked", { state: "blocked" as const }, "building", "blocked"],
    ["cancelled", { state: "cancelled" as const }, "parked", "cancelled"],
    ["interrupted", { state: "running" as const, interrupted: true, running: false }, "building", "interrupted"],
    ["not yet started", { state: null }, "building", "launching session"],
    ["done and merged", { state: "done" as const, merged: "abc" }, "landed", "done"],
    ["done without a merge", { state: "done" as const, merged: null }, "parked", "done"],
  ])("places a %s task in %s, showing its state", (_name, fields, section, stateLabel) => {
    const candidate = task("t1", fields)
    expect(placement(candidate)).toEqual([section])
    expect(Object.values(fastLaneSections([candidate], NOW_MS, NONE)).flat()[0].stateLabel).toBe(stateLabel)
  })

  it.each([
    ["running", false, "running"], ["reviewing", false, "review"], ["merging", false, "review"], ["cancelled", false, "quiet"],
    [null, false, "waiting"], ["waiting_answer", false, "blocked"], ["waiting_answer", true, "blocked"],
  ] as const)("marks a %s task, interrupted: %s, as %s", (state, interrupted, tone) => {
    const sections = fastLaneSections([task("t1", { state, interrupted })], NOW_MS, NONE)
    expect(Object.values(sections).flat()[0].look.tone).toBe(tone)
  })

  it("takes title, landing time and coder handle from the task", () => {
    const { landed } = fastLaneSections([task("t1", { title: "Merged", state: "done", merged: "abc" })], NOW_MS, NONE)
    expect(landed[0]).toMatchObject({ title: "Merged", agentHandle: "coder:t1", landedMs: NOW_MS })
  })

  it("leaves out tasks of a wave", () => {
    expect(placement(task("t1", { wave: "wave1", state: "done", merged: "abc" }))).toEqual([])
  })

  it("hides finished tasks older than 7 days and keeps active ones whatever their age", () => {
    const old = 8
    expect(placement(task("landed", { state: "done", merged: "abc" }, old))).toEqual([])
    expect(placement(task("cancelled", { state: "cancelled" }, old))).toEqual([])
    expect(placement(task("landed", { state: "done", merged: "abc" }, 6))).toEqual(["landed"])
    expect(placement(task("blocked", { state: "blocked" }, old))).toEqual(["building"])
    expect(placement(task("interrupted", { state: "running", interrupted: true }, old))).toEqual(["building"])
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
