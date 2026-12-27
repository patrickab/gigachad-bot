// Tests of the brainstorm reader against a stubbed factory: what it asks for, and what it shows of loaded texts and plan parts.
import { beforeEach, expect, it, vi } from "vitest"
import { ANSWER_SAMPLES } from "@/lib/factory-answers/answer-samples"
import type { Brainstorm } from "@/lib/domain/brainstorm"

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("../../api", () => ({ callFactory }))
import { createBrainstormReader } from "../brainstormReader"

const WHOLE = ANSWER_SAMPLES["brainstorm.get"]
const PLAN_ID = "plan-1"
const TEXT_IDS = ["idea-1", "decision-1", "specification-1", "specification-2"]

let slim: typeof ANSWER_SAMPLES["brainstorm.get slim"]
let details: typeof ANSWER_SAMPLES["brainstorm.details"]
let shown: Brainstorm | null

beforeEach(() => {
  slim = structuredClone(ANSWER_SAMPLES["brainstorm.get slim"])
  details = structuredClone(ANSWER_SAMPLES["brainstorm.details"])
  shown = null
  callFactory.mockReset().mockImplementation(answerAsFactory)
})

async function answerAsFactory(action: string, { plans = [], texts = [] }: { plans?: string[]; texts?: string[] }) {
  if (action === "brainstorm.get") return structuredClone(slim)
  const pick = <T,>(entries: Record<string, T>, ids: string[]) => Object.fromEntries(Object.entries(entries).filter(([id]) => ids.includes(id)))
  return structuredClone({ version: 1, plans: pick(details.plans, plans), texts: pick(details.texts, texts) })
}
const createReader = () => createBrainstormReader({ repo: "/r" }, (brainstorm) => { shown = brainstorm })
const detailCalls = () => callFactory.mock.calls.filter(([action]) => action === "brainstorm.details").map(([, params]) => params)
const sortedIds = (items: { id: string }[]) => items.map(({ id }) => id).sort()

function changeIdea(seq: number, text: string) {
  slim.logs.idea.items[0].seq = seq
  details.texts["idea-1"] = { seq, fields: { text } }
}
function changePlanPart(key: string, title: string) {
  slim.settledPlans[PLAN_ID].key = key
  details.plans[PLAN_ID].key = key
  details.plans[PLAN_ID].part.graphNodes[0].title = title
}
const nodeTitles = (brainstorm: Brainstorm | null) => brainstorm?.graph.nodes.map(({ title }) => title)

it("answers without the texts, then loads them all in one call, later only those that changed", async () => {
  const reader = createReader()
  const first = await reader.read()
  expect([...first.unloadedTextIds ?? []].sort()).toEqual([...TEXT_IDS].sort())
  expect(first.logs.idea.items[0]).not.toHaveProperty("text")

  await reader.loadMissing()
  expect(shown?.logs.idea).toEqual(WHOLE.logs.idea)
  expect(shown?.logs.specification).toEqual(WHOLE.logs.specification)
  expect(shown?.unloadedTextIds?.size).toBe(0)

  changeIdea(7, "changed")
  await reader.read()
  await reader.loadMissing()
  expect(shown?.logs.idea.items[0].text).toBe("changed")
  expect(detailCalls()).toEqual([{ repo: "/r", texts: expect.arrayContaining(TEXT_IDS) }, { repo: "/r", texts: ["idea-1"] }])
})

it("never shows a text of an older seq", async () => {
  const reader = createReader()
  await reader.read()
  await reader.loadMissing()
  slim.logs.idea.items[0].seq = 7

  const changed = await reader.read()
  await reader.loadMissing()
  for (const brainstorm of [changed, await reader.read()]) {
    expect(brainstorm.logs.idea.items[0]).not.toHaveProperty("text")
    expect([...brainstorm.unloadedTextIds ?? []]).toEqual(["idea-1"])
  }
})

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

it("asks a factory that does not know `slim` for the whole answer", async () => {
  callFactory.mockReset()
    .mockRejectedValueOnce(new Error("invalid: brainstorm.get: unknown field slim; valid fields: repo"))
    .mockResolvedValue(WHOLE)
  const reader = createReader()
  const first = await reader.read()
  await reader.loadMissing()
  expect(first).toEqual(WHOLE)
  expect(await reader.read()).toBe(first)
  expect(callFactory.mock.calls.map(([, params]) => params)).toEqual([{ repo: "/r", slim: true }, { repo: "/r" }, { repo: "/r" }])
})

it("keeps the answer when a load fails and tries again", async () => {
  const reader = createReader()
  const first = await reader.read()
  callFactory.mockRejectedValueOnce(new Error("down"))
  await expect(reader.loadMissing()).rejects.toThrow("down")
  expect(shown).toBeNull()
  expect(await reader.read()).toBe(first)

  await reader.loadMissing()
  expect(shown?.logs.idea).toEqual(WHOLE.logs.idea)
})
