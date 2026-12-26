import { beforeEach, expect, it, vi } from "vitest"
import { ANSWER_SAMPLES } from "@/lib/factory-answers/answer-samples"

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("../../api", () => ({ callFactory }))
import { createBrainstormReader } from "../brainstormReader"

const SAMPLE = ANSWER_SAMPLES["brainstorm.get"]
const [settledNode, ...liveNodes] = SAMPLE.graph.nodes
const LIVE = { ...SAMPLE, graph: { ...SAMPLE.graph, nodes: liveNodes } }
const partOf = (title: string) => ({ graphNodes: [{ ...settledNode, title }], workNodes: [], points: [] })
const answers = (settled: unknown, live: object = LIVE) => callFactory.mockResolvedValueOnce(structuredClone({ ...live, settled }))
const titles = (brainstorm: { graph: { nodes: { title: string }[] } }) => brainstorm.graph.nodes.map(({ title }) => title)

beforeEach(() => callFactory.mockReset())

it("asks for the settled part once and stays whole without it", async () => {
  const read = createBrainstormReader({ repo: "/r" })
  answers({ key: "k1", part: partOf("old") })
  const first = await read()
  expect(titles(first)).toEqual([...liveNodes.map(({ title }) => title), "old"])

  answers({ key: "k1", part: null })
  expect(await read()).toBe(first)
  expect(callFactory.mock.calls).toEqual([["brainstorm.get", { repo: "/r", held: "" }], ["brainstorm.get", { repo: "/r", held: "k1" }]])

  answers({ key: "k1", part: null }, { ...LIVE, graph: { ...LIVE.graph, nodes: [] } })
  expect(titles(await read())).toEqual(["old"])
})

it("takes a settled part that changed in place of the held one", async () => {
  const read = createBrainstormReader({ repo: "/r" })
  answers({ key: "k1", part: partOf("old") })
  await read()
  answers({ key: "k2", part: partOf("changed") })
  expect(titles(await read()).at(-1)).toBe("changed")
  answers({ key: "k2", part: null })
  await read()
  expect(callFactory).toHaveBeenLastCalledWith("brainstorm.get", { repo: "/r", held: "k2" })
})

it("does not hold a settled part it could not check", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {})
  const read = createBrainstormReader({ repo: "/r" })
  answers({ key: "k1", part: { ...partOf("old"), graphNodes: [{ id: "x" }] } })
  await expect(read()).rejects.toThrow("brainstorm.get: graph.nodes")
  answers({ key: "k1", part: partOf("old") })
  await read()
  expect(callFactory).toHaveBeenLastCalledWith("brainstorm.get", { repo: "/r", held: "" })
})

it("asks a factory that does not know `held` for the whole answer", async () => {
  const read = createBrainstormReader({ repo: "/r" })
  callFactory.mockRejectedValueOnce(new Error("invalid: brainstorm.get: unknown field held; valid fields: repo")).mockResolvedValue(SAMPLE)
  const first = await read()
  expect(first).toEqual(SAMPLE)
  expect(await read()).toBe(first)
  expect(callFactory.mock.calls.map(([, params]) => params)).toEqual([{ repo: "/r", held: "" }, { repo: "/r" }, { repo: "/r" }])
})
