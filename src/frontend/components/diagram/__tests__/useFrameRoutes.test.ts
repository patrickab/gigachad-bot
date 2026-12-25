// useFrameRoutes with the real library behind a stand-in for the browser's worker: where a nested frame's routes land, what is
// drawn until they arrive, and when a frame is routed again.
import path from "node:path"
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, expect, it, vi } from "vitest"
import type { NestableCard } from "@/components/diagram/nestedNodes"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import type { Point } from "@/lib/domain/edgeRouting"
import { answerRequest, loadLibrary, type RoutingRequest } from "@/lib/domain/edgeRoutingWorker"

const router = vi.hoisted(() => ({ requests: [] as RoutingRequest[] }))

vi.stubGlobal("Worker", class {
  onmessage: ((event: { data: unknown }) => void) | null = null
  postMessage(request: RoutingRequest) {
    if (request.input.edges.length > 0) router.requests.push(request)
    void answerRequest(request).then((data) => act(() => this.onmessage?.({ data })))
  }
})

beforeAll(() => loadLibrary(path.resolve(__dirname, "../../../node_modules/libavoid-js/dist/libavoid.wasm")))
beforeEach(() => { router.requests = [] })

const FRAME_PADDING = 24
const CONNECTIONS = [{ id: "a->b", source: "a", target: "b" }]

/** Two connected cards with a third between them, in a frame inside a frame; `origin` is the outer frame's corner. */
function nestedCards(origin: Point, targetY = 200): NestableCard[] {
  const at = (x: number, y: number): Point => ({ x: origin.x + x, y: origin.y + y })
  return [
    { id: "outer", parent: null, position: at(0, 0), width: 700, height: 600 },
    { id: "inner", parent: "outer", position: at(20, 100), width: 600, height: 450 },
    { id: "a", parent: "inner", position: at(40, 200), width: 100, height: 60 },
    { id: "between", parent: "inner", position: at(200, 200), width: 100, height: 60 },
    { id: "b", parent: "inner", position: at(400, targetY), width: 100, height: 60 },
  ]
}

/** Whether a route from a to b, both at height `y`, leaves the straight line. */
const isDetour = (route: Point[], y: number) => route.some((point) => point.y !== y)

const renderRoutes = () =>
  renderHook(({ cards }) => useFrameRoutes(cards, CONNECTIONS, FRAME_PADDING), { initialProps: { cards: nestedCards({ x: 1000, y: 500 }) } })

async function renderRouted() {
  const hook = renderRoutes()
  await waitFor(() => expect(isDetour(hook.result.current.get("a->b")!, 730)).toBe(true))
  return hook
}

it("draws a nested frame's connection straight at first, then around the card between, in absolute coordinates", async () => {
  const { result } = renderRoutes()
  expect(isDetour(result.current.get("a->b")!, 730)).toBe(false)

  await waitFor(() => expect(isDetour(result.current.get("a->b")!, 730)).toBe(true))
  const route = result.current.get("a->b")!
  expect([route[0], route.at(-1)]).toEqual([{ x: 1140, y: 730 }, { x: 1400, y: 730 }])
  const isClearOfCardBetween = route.some(({ y }) => y < 700 || y > 760)
  expect(isClearOfCardBetween).toBe(true)
})

it("moves a frame's routes along with it without routing again", async () => {
  const { result, rerender } = await renderRouted()
  const route = result.current.get("a->b")!
  rerender({ cards: nestedCards({ x: 0, y: 0 }) })
  expect(result.current.get("a->b")).toEqual(route.map(({ x, y }) => ({ x: x - 1000, y: y - 500 })))
  await act(async () => {})
  expect(router.requests).toHaveLength(1)
})

it("keeps the last route, attached to its cards, until a card moved inside the frame is routed again", async () => {
  const { result, rerender } = await renderRouted()
  const routed = result.current.get("a->b")!
  rerender({ cards: nestedCards({ x: 1000, y: 500 }, 300) })
  const kept = result.current.get("a->b")!
  const lane = (route: Point[]) => route.slice(2, -2)
  expect(lane(kept)).toEqual(lane(routed))
  expect(kept.at(-1)).toEqual({ x: 1400, y: 830 })

  await waitFor(() => expect(result.current.get("a->b")).not.toEqual(kept))
  expect(result.current.get("a->b")!.at(-1)).toEqual({ x: 1400, y: 830 })
  expect(router.requests).toHaveLength(2)
})
