// @vitest-environment node
// Tests that a plan and its goals stand where, and read as, the factory's judgement in their work nodes says.
import type { WorkNode, WorkState } from "agent-factory/answers"
import { expect, it } from "vitest"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import { brainstormOverview, type OverviewSectionKey, type PlanCard } from "../brainstormOverview"
import { planGoals } from "../planGoals"
import { nodeFacts } from "../planGraph/planGraphModel"
import { brainstormOf, graphNode, plan, specification, workNode } from "./brainstormBuilders"

/** A plan "p" with the goal "s" and these nodes. */
function planOf(workNodes: WorkNode[], { graphNodes = [], isStarted = true }: { graphNodes?: BrainstormGraphNode[]; isStarted?: boolean } = {}) {
  const records = { plan: [plan("p", { factory_plans: isStarted ? ["repo/plan"] : [] })], specification: [specification("s", "p")] }
  const brainstorm = { ...brainstormOf(records, graphNodes), work: { nodes: workNodes } }
  const [section] = brainstormOverview(brainstorm)
  return { section: section.key, card: section.cards[0] as PlanCard, brainstorm }
}

it.each<[state: WorkState, isStarted: boolean, section: OverviewSectionKey]>([
  ["draft", false, "next"], ["ready", false, "next"], ["stuck", false, "next"],
  ["running", true, "building"], ["stuck", true, "building"],
  ["done", true, "landed"], ["cancelled", true, "parked"],
])("places a %s plan, started: %s, in %s", (state, isStarted, section) => {
  expect(planOf([workNode("plan", "p", null, state)], { isStarted }).section).toBe(section)
})

it.each<[mergedGoals: number, section: OverviewSectionKey]>([[0, "next"], [1, "building"]])(
  "places a plan that waits with its architect done and %i goals merged in %s", (done, section) => {
    const architect = graphNode("agent", "architect", ["p"], { span: { start: "2025-01-01T10:00:00.000Z", end: "2025-01-01T11:00:00.000Z" } })
    expect(planOf([workNode("plan", "p", null, "waiting", { progress: { done, total: 2 } })], { graphNodes: [architect] }).section).toBe(section)
  })

it.each<[name: string, waveStates: WorkState[], label: string]>([
  ["a blocked wave replaced by a building one", ["stuck", "running"], "Running"],
  ["a merged wave and a cancelled later one", ["done", "cancelled"], "Finished"],
  ["an interrupted wave", ["stuck"], "Blocked"],
  ["no wave", [], "Not started"],
])("shows a goal with %s by its current wave", (_name, waveStates, label) => {
  const waveIds = waveStates.map((_, index) => `w${index}`)
  const { card, brainstorm: { work, graph } } = planOf(
    [workNode("plan", "p", null, "running"), ...waveStates.map((state, index) => workNode("wave", waveIds[index], "p", state))],
    { graphNodes: waveIds.map((id) => graphNode("wave", id, ["s"])) },
  )
  expect(planGoals(card, work, nodeFacts(work, graph.nodes)).map(({ look }) => look.label)).toEqual([label])
})
