// @vitest-environment node
// Tests of what a plan and its goals say of their state, by their waves and agents.
import type { GraphStatus } from "agent-factory/answers"
import { expect, it } from "vitest"
import type { Brainstorm, BrainstormGraphNode } from "@/lib/domain/brainstorm"
import { brainstormOverview, type PlanCard } from "../brainstormOverview"
import { LOOK_BY_STATUS, type WorkStatus } from "../planStatus"
import { brainstormOf, graphNode, plan, specification } from "./brainstormBuilders"

const START = "2025-01-01T10:00:00.000Z"

const architect = (end: string | null) => graphNode("agent", "arch", ["p"], { span: { start: START, end } })

/** One started plan "p" with these goals and nodes under it. */
const brainstormOfPlan = (goalIds: readonly string[], extraNodes: BrainstormGraphNode[], statuses: Record<string, GraphStatus> = {}) => brainstormOf(
  { plan: [plan("p", { factory_plans: ["repo/plan"] })], specification: goalIds.map((id) => specification(id, "p")) }, extraNodes, { p: "building", ...statuses },
)

const planCardOf = (brainstorm: Brainstorm) =>
  brainstormOverview(brainstorm).flatMap((section) => section.cards).find((candidate) => candidate.kind === "plan") as PlanCard
const goalLooks = (brainstorm: Brainstorm) => planCardOf(brainstorm).specifications.map(({ look }) => look)

/** The later a wave stands in the list, the later it started. */
const wavesOf = (parentId: string, states: readonly (string | null)[]) => states.map((state, index) =>
  graphNode("wave", `${parentId}-w${index}`, [parentId], { state, span: { start: `2025-01-0${index + 1}T00:00:00.000Z`, end: null } }))

it.each<[name: string, waveStates: (string | null)[], expected: WorkStatus]>([
  ["an earlier blocked and a later building wave", ["blocked", "building"], "blocked"],
  ["a building and a reviewing wave", ["orchestrating", "reviewing"], "running"],
  ["a merging and a queued wave", ["merging", "queued"], "landing"],
  ["a merged and a queued wave", ["merged", "queued"], "waiting"],
  ["a merged and a cancelled wave", ["merged", "cancelled"], "done"],
  ["cancelled waves only", ["cancelled"], "cancelled"],
  ["a wave without a state", [null], "waiting"],
  ["no wave", [], "waiting"],
])("shows a goal with %s by the most severe of them", (_name, waveStates, expected) => {
  expect(goalLooks(brainstormOfPlan(["s1"], wavesOf("s1", waveStates)))).toEqual([LOOK_BY_STATUS[expected]])
})

it("shows a landed goal as done whatever its waves", () => {
  expect(goalLooks(brainstormOfPlan(["s1"], wavesOf("s1", ["blocked"]), { s1: "landed" }))).toEqual([LOOK_BY_STATUS.done])
})

it("shows a shared wave's state on each goal it serves", () => {
  expect(goalLooks(brainstormOfPlan(["s1", "s2"], [graphNode("wave", "shared", ["p", "s1", "s2"], { state: "building" })]))).toEqual([LOOK_BY_STATUS.running, LOOK_BY_STATUS.running])
})

it.each<[name: string, specificationWave: string | null, extraNodes: BrainstormGraphNode[], planStatus: GraphStatus, expected: WorkStatus]>([
  ["landed", "blocked", [], "landed", "done"],
  ["cancelled", "merged", [], "cancelled", "cancelled"],
  ["with a blocked specification beside a building wave without one", "blocked", wavesOf("p", ["building"]), "building", "blocked"],
  ["with a blocked wave without a specification", "building", wavesOf("p", ["blocked"]), "building", "blocked"],
  ["with a landing wave without a specification", "merged", wavesOf("p", ["merging"]), "building", "landing"],
  ["with a landing specification beside a building wave without one", "reviewing", wavesOf("p", ["building"]), "building", "running"],
  ["with only a wave without a specification building", "queued", wavesOf("p", ["building"]), "building", "running"],
  ["with a merged specification and nothing else begun", "merged", [], "building", "running"],
  ["landing while its own agent runs", "reviewing", [architect(null)], "building", "landing"],
  ["whose own agent is done and whose work waits", "queued", [architect("2025-01-01T11:00:00.000Z")], "building", "running"],
  ["whose work waits", "queued", [], "building", "waiting"],
])("shows the state of a plan %s", (_name, specificationWave, extraNodes, planStatus, expected) => {
  const brainstorm = brainstormOfPlan(["s1"], [...wavesOf("s1", [specificationWave]), ...extraNodes], { p: planStatus })
  expect(planCardOf(brainstorm).look).toBe(LOOK_BY_STATUS[expected])
})
