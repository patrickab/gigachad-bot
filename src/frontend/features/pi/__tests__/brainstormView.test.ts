import { describe, expect, it } from "vitest"
import type { InFactoryPlan } from "@/lib/domain/brainstorm"
import type { FactoryPlan, FactoryPlanWave } from "@/lib/domain/factory"
import { inFactoryCard } from "../brainstormView"

const wave = (tag: string, stage: FactoryPlanWave["stage"], cost: number): FactoryPlanWave =>
  ({ id: tag, tag, title: tag, stage, goals: [], cost, tasks: [] })
const entry = (waves: FactoryPlanWave[]): InFactoryPlan => ({
  plan: { id: "plan-1", seq: 1, at: "2025-01-01", by: "me", plan_name: "p1", approved: "yes", priority: 0 },
  factory: { store: "team/p1", at: "2025-01-02", goals: [], waves, execution: null } as FactoryPlan,
})

describe("inFactoryCard", () => {
  it.each([
    { name: "no waves", waves: [], state: "planning", cost: 0, progress: undefined, rows: [] },
    {
      name: "settled waves",
      waves: [wave("a", "merged", 1), wave("b", "cancelled", 0)],
      state: "done", cost: 100, progress: { done: 1, total: 2 },
      rows: [{ label: "a", text: "merged · $1.00" }, { label: "b", text: "cancelled · $0.0000" }],
    },
    {
      name: "one wave building",
      waves: [wave("a", "merged", 1.234), wave("b", "building", 2.5)],
      state: "running", cost: 373, progress: { done: 1, total: 2 },
      rows: [{ label: "a", text: "merged · $1.23" }, { label: "b", text: "building · $2.50" }],
    },
  ])("$name", ({ waves, state, cost, progress, rows }) => {
    const card = inFactoryCard(entry(waves))
    expect(card).toMatchObject({ title: "p1", tone: "quiet", state, cost, rows })
    expect(card.progress).toEqual(progress)
  })
})
