// Tests how the graph of a repository's map is shared, read again and dropped.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import type { MapGraph } from "@/lib/domain/repoMap"

const readGraph = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client", () => ({ readRepoMapGraph: readGraph }))

import { useRepoGraph } from "../repoGraphs"

const graphNamed = (viewsHash: string): MapGraph => ({ repository: "repo", parseErrorFileCount: 0, viewsHash, edges: [], nodes: [] })
const PAUSE_MS = 10_000
const settle = () => act(async () => { await vi.advanceTimersByTimeAsync(0) })
const nextRead = () => act(async () => { await vi.advanceTimersByTimeAsync(PAUSE_MS) })
const follow = (isShown = true) => renderHook((props: { isShown: boolean }) => useRepoGraph("repo", props.isShown), { initialProps: { isShown } })

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  readGraph.mockReset()
})

it("reads once for two viewers, passes the revision back and keeps the graph while it is unchanged", async () => {
  readGraph.mockResolvedValueOnce({ value: graphNamed("1"), revision: "r1" }).mockResolvedValue(null)
  const first = follow()
  const second = follow()
  await settle()
  expect(readGraph.mock.calls).toEqual([["repo", null]])

  await nextRead()
  expect(readGraph.mock.calls.at(-1)).toEqual(["repo", "r1"])
  expect([first, second].map(({ result }) => result.current.graph?.viewsHash)).toEqual(["1", "1"])
})

it("drops the graph with its last viewer", async () => {
  readGraph.mockResolvedValueOnce({ value: graphNamed("1"), revision: "r1" }).mockReturnValue(new Promise(() => {}))
  const viewer = follow()
  await settle()
  viewer.unmount()

  expect(follow().result.current).toEqual({ graph: null, error: null })
  expect(readGraph.mock.calls.at(-1)).toEqual(["repo", null])
})

it.each(["answer", "failure"])("ignores the %s of a read whose viewers left", async (outcome) => {
  let finish = () => {}
  readGraph.mockReturnValueOnce(new Promise((resolve, reject) => {
    finish = () => outcome === "answer" ? resolve({ value: graphNamed("late"), revision: "r0" }) : reject(new Error("late"))
  })).mockResolvedValue({ value: graphNamed("new"), revision: "r1" })
  follow().unmount()
  const viewer = follow()
  await settle()
  finish()
  await settle()

  expect(viewer.result.current).toEqual({ graph: graphNamed("new"), error: null })
})

it("pauses while no viewer is on screen, keeps the graph and reads at once when one is again", async () => {
  readGraph.mockResolvedValue({ value: graphNamed("1"), revision: "r1" })
  const viewer = follow()
  await settle()
  viewer.rerender({ isShown: false })
  await nextRead()
  expect(readGraph).toHaveBeenCalledTimes(1)
  expect(viewer.result.current.graph?.viewsHash).toBe("1")

  viewer.rerender({ isShown: true })
  await settle()
  expect(readGraph).toHaveBeenCalledTimes(2)
})
