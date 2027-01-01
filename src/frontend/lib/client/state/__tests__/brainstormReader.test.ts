// Tests of the brainstorm reader against a stubbed factory: what it asks for, and what it shows of loaded plan parts.
import { beforeEach, expect, it, vi } from "vitest"
import { ANSWER_SAMPLES } from "@/lib/factory-answers/answer-samples"
import type { Brainstorm } from "@/lib/domain/brainstorm"

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("../../api", () => ({ callFactory }))
import { ApiError } from "../../http/request"
import { createBrainstormReader } from "../brainstormReader"

const PLAN_ID = "plan-1"

let slim: typeof ANSWER_SAMPLES["brainstorm.get slim"]
let details: typeof ANSWER_SAMPLES["brainstorm.details"]
let shown: Brainstorm | null

beforeEach(() => {
  slim = structuredClone(ANSWER_SAMPLES["brainstorm.get slim"])
  details = structuredClone(ANSWER_SAMPLES["brainstorm.details"])
  shown = null
  callFactory.mockReset().mockImplementation(answerAsFactory)
})

async function answerAsFactory(action: string, { plans = [] }: { plans?: string[] }) {
  if (action === "brainstorm.get") return structuredClone(slim)
  const asked = Object.entries(details.plans).filter(([id]) => plans.includes(id))
  return structuredClone({ ...details, plans: Object.fromEntries(asked) })
}
const createReader = () => createBrainstormReader({ repo: "/r" }, (brainstorm) => { shown = brainstorm })
const detailCalls = () => callFactory.mock.calls.filter(([action]) => action === "brainstorm.details").map(([, params]) => params)
const sortedIds = (items: { id: string }[]) => items.map(({ id }) => id).sort()

function changePlanPart(key: string, title: string) {
  slim.settledPlans[PLAN_ID].key = key
  details.plans[PLAN_ID].key = key
  details.plans[PLAN_ID].part.graphNodes[0].title = title
}
const nodeTitles = (brainstorm: Brainstorm | null) => brainstorm?.graph.nodes.map(({ title }) => title)

it("holds everything of a plan's part beside the slim answer once it is loaded", async () => {
  const { part } = details.plans[PLAN_ID]
  const reader = createReader()
  await reader.read()
  await Promise.all([reader.loadMissing(), reader.loadPlan(PLAN_ID)])
  expect(shown?.settledPlans).toEqual({})
  expect(sortedIds(shown?.graph.nodes ?? [])).toEqual(sortedIds([...slim.graph.nodes, ...part.graphNodes]))
  expect(sortedIds(shown?.work?.nodes ?? [])).toEqual(sortedIds([...slim.work.nodes, ...part.workNodes]))
  expect(shown?.logs.point.items).toEqual(part.points)
  expect(shown?.logs.feedback.items).toEqual(part.feedback)
})

it("holds the part's specification whole in the slim item's place, once", async () => {
  const [whole] = details.plans[PLAN_ID].part.specifications!
  const slimItems = slim.logs.specification.items
  slimItems.find(({ id }) => id === whole.id)!.seq = whole.seq + 1
  const reader = createReader()
  await reader.read()
  await reader.loadPlan(PLAN_ID)
  expect(shown?.logs.specification.items).toEqual(slimItems.map((item) => (item.id === whole.id ? whole : item)))
})

it("keeps the specifications of an older factory, whose parts hold none", async () => {
  slim.logs.specification.items = structuredClone(ANSWER_SAMPLES["brainstorm.get"].logs.specification.items)
  delete details.plans[PLAN_ID].part.specifications
  const reader = createReader()
  await reader.read()
  await reader.loadPlan(PLAN_ID)
  expect(shown?.settledPlans).toEqual({})
  expect(shown?.logs.specification.items).toEqual(slim.logs.specification.items)
})

it("reads every specification text from a factory that refuses to leave them out", async () => {
  const { items } = ANSWER_SAMPLES["brainstorm.get"].logs.specification
  slim.logs.specification.items = structuredClone(items)
  callFactory.mockImplementation(async (action: string, params: Record<string, unknown>) => {
    if ("foldSpecificationTexts" in params) throw new ApiError("unknown parameter", 400, "invalid")
    return answerAsFactory(action, params)
  })
  const brainstorm = await createReader().read()
  expect(brainstorm.logs.specification.items).toEqual(items)
})

it("holds a node once that the slim answer and a loaded part both carry", async () => {
  const [keptWave] = details.plans[PLAN_ID].part.workNodes
  slim.work.nodes.push(keptWave)
  const reader = createReader()
  await reader.read()
  await reader.loadPlan(PLAN_ID)
  expect(shown?.work?.nodes.filter(({ id }) => id === keptWave.id)).toHaveLength(1)
})

it("loads a loaded plan again when its key changed and shows the held part meanwhile", async () => {
  changePlanPart("k1", "old")
  const reader = createReader()
  await reader.read()
  await reader.loadPlan(PLAN_ID)
  await reader.loadMissing()
  callFactory.mockClear()

  changePlanPart("k2", "new")
  const meanwhile = await reader.read()
  expect(nodeTitles(meanwhile)).toContain("old")
  expect(meanwhile.settledPlans).toEqual({})
  await reader.loadMissing()
  expect(nodeTitles(shown)).toContain("new")
  expect(nodeTitles(shown)).not.toContain("old")
  expect(detailCalls()).toEqual([{ repo: "/r", plans: [PLAN_ID] }])
})

it("loads several plans asked for at one time in one call", async () => {
  slim.settledPlans["plan-2"] = { ...slim.settledPlans[PLAN_ID], key: "other" }
  details.plans["plan-2"] = { key: "other", part: { graphNodes: [], workNodes: [], points: [], feedback: [] } }
  const reader = createReader()
  await reader.read()
  await Promise.all([reader.loadPlan(PLAN_ID), reader.loadPlan("plan-2")])
  expect(detailCalls()).toEqual([{ repo: "/r", plans: [PLAN_ID, "plan-2"] }])
  expect(shown?.settledPlans).toEqual({})
})

it("answers the same object while nothing changed", async () => {
  const reader = createReader()
  const first = await reader.read()
  expect(await reader.read()).toBe(first)
  await reader.loadMissing()
  await reader.loadPlan(PLAN_ID)
  const loaded = shown
  expect(await reader.read()).toBe(loaded)
  await reader.loadMissing()
  expect(shown).toBe(loaded)
})

it("keeps the answer when a load fails and tries again", async () => {
  const reader = createReader()
  const first = await reader.read()
  callFactory.mockRejectedValueOnce(new Error("down"))
  await expect(reader.loadPlan(PLAN_ID)).rejects.toThrow("down")
  expect(shown).toBeNull()
  expect(await reader.read()).toBe(first)

  await reader.loadPlan(PLAN_ID)
  expect(shown?.settledPlans).toEqual({})
})
