// useFrameRoutes with the real router: where a nested frame's routes land, and when a frame is routed again.
import path from "node:path"
import { renderHook, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, expect, it, vi } from "vitest"
import type { NestableCard } from "@/components/diagram/nestedNodes"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import { loadRouter, routeEdges, type Point } from "@/lib/domain/edgeRouting"

vi.mock("@/lib/domain/edgeRouting", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/lib/domain/edgeRouting")>()
  return { ...original, routeEdges: vi.fn(original.routeEdges) }
})

beforeAll(async () => {
  expect(await loadRouter(path.resolve(__dirname, "../../../node_modules/libavoid-js/dist/libavoid.wasm"))).toBe(true)
})
beforeEach(() => { vi.mocked(routeEdges).mockClear() })

const FRAME_PADDING = 24
const CONNECTIONS = [{ id: "a->b", source: "a", target: "b" }]

/** Two connected cards in a frame inside a frame; `origin` is the outer frame's corner. */
function nestedCards(origin: Point, targetX = 200): NestableCard[] {
  const at = (x: number, y: number): Point => ({ x: origin.x + x, y: origin.y + y })
  return [
    { id: "outer", parent: null, position: at(0, 0), width: 600, height: 400 },
    { id: "inner", parent: "outer", position: at(20, 100), width: 500, height: 250 },
    { id: "a", parent: "inner", position: at(40, 200), width: 100, height: 60 },
    { id: "b", parent: "inner", position: at(targetX, 200), width: 100, height: 60 },
  ]
}

async function renderRoutes(cards: NestableCard[]) {
  const hook = renderHook(({ current }) => useFrameRoutes(current, CONNECTIONS, FRAME_PADDING), { initialProps: { current: cards } })
  await waitFor(() => expect(routeEdges).toHaveBeenCalled())
  return hook
}

it("answers a nested frame's routes in absolute coordinates", async () => {
  const { result } = await renderRoutes(nestedCards({ x: 1000, y: 500 }))
  expect(result.current.get("a->b")).toEqual([{ x: 1140, y: 730 }, { x: 1200, y: 730 }])
})

it("moves a frame's routes along with it without routing again", async () => {
  const { result, rerender } = await renderRoutes(nestedCards({ x: 1000, y: 500 }))
  const routingCount = vi.mocked(routeEdges).mock.calls.length
  rerender({ current: nestedCards({ x: 0, y: 0 }) })
  expect(result.current.get("a->b")).toEqual([{ x: 140, y: 230 }, { x: 200, y: 230 }])
  expect(routeEdges).toHaveBeenCalledTimes(routingCount)
})

it("routes a frame again when a card inside it moved", async () => {
  const { result, rerender } = await renderRoutes(nestedCards({ x: 0, y: 0 }))
  rerender({ current: nestedCards({ x: 0, y: 0 }, 300) })
  expect(result.current.get("a->b")).toEqual([{ x: 140, y: 230 }, { x: 300, y: 230 }])
})
