// useFrameRoutes with the real library behind a stand-in for the browser's worker: where a nested frame's routes land, what is
// drawn until they arrive, when a frame is routed again, and how the connections of a dense graph run.
import path from "node:path"
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, expect, it, vi } from "vitest"
import type { NestableCard } from "@/components/diagram/nestedNodes"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import { isClearOfCards, type Point, type Routes } from "@/lib/domain/edgeRouting"
import { answerRequest, loadRouting, type RoutingRequest } from "@/lib/domain/libavoidRouting"

const router = vi.hoisted(() => ({ requests: [] as RoutingRequest[] }))

vi.stubGlobal("Worker", class {
  onmessage: ((event: { data: unknown }) => void) | null = null
  postMessage(request: RoutingRequest) {
    if (request.input.edges.length > 0) router.requests.push(request)
    void answerRequest(request).then((data) => act(() => this.onmessage?.({ data })))
  }
})

beforeAll(async () => { await loadRouting(path.resolve(__dirname, "../../../node_modules/libavoid-js/dist/libavoid.wasm")) })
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
  const unrouted = hook.result.current
  await waitFor(() => expect(hook.result.current).not.toBe(unrouted))
  return hook
}

it("draws a nested frame's connection around the card between, at first too, in absolute coordinates", async () => {
  const { result } = renderRoutes()
  const unrouted = result.current
  const cardBetween = { x: 1220, y: 700, width: 100, height: 60 }
  expect(isClearOfCards(unrouted.get("a->b")!, [cardBetween])).toBe(true)

  await waitFor(() => expect(result.current).not.toBe(unrouted))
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

const CARDS_PER_COLUMN = 4

/** Twenty tasks in columns of four, each waiting for up to three of earlier columns, many of them across several. */
function denseGraph() {
  const cards = Array.from({ length: 20 }, (_, index) => ({
    id: `t${index}`, parent: null, width: 200, height: 100,
    position: { x: Math.floor(index / CARDS_PER_COLUMN) * 300, y: (index % CARDS_PER_COLUMN) * 180 },
  }))
  const connections = cards.slice(CARDS_PER_COLUMN).flatMap(({ id }, index) => {
    const earlierCount = index - (index % CARDS_PER_COLUMN) + CARDS_PER_COLUMN
    const candidates = [index % 5, (index * 3) % earlierCount, earlierCount - 1]
    const sourceIndexes = new Set(candidates.slice(0, 1 + (index % 3)).map((source) => source % earlierCount))
    return [...sourceIndexes].map((source) => ({ id: `t${source}->${id}`, source: `t${source}`, target: id }))
  })
  return { cards, connections }
}

const targetOf = (id: string) => id.split("->")[1]

/** Every other unit along a route, from its end back to its start. */
function pointsFromEnd(route: Point[]): Point[] {
  return route.toReversed().slice(1).flatMap((to, index) => {
    const from = route[route.length - 1 - index]
    const steps = Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / 2)
    return Array.from({ length: steps }, (_, step) => ({ x: from.x + (to.x - from.x) * step / steps, y: from.y + (to.y - from.y) * step / steps }))
  })
}

const isOnRoute = ({ x, y }: Point, route: Point[]) => route.slice(1).some((to, index) => {
  const from = route[index]
  return x > Math.min(from.x, to.x) - 0.5 && x < Math.max(from.x, to.x) + 0.5 && y > Math.min(from.y, to.y) - 0.5 && y < Math.max(from.y, to.y) + 0.5
})

/** Long enough to be seen as one line: routes nudged apart part within the clearance of 10. */
const SHORTEST_TRUNK_POINTS = 6

/** Pairs of connections to one target that do not run into it as one line, or meet again after parting. */
function unbundledPairs(routes: Routes): string[] {
  const entries = [...routes]
  return entries.flatMap(([id, route], index) => entries.slice(index + 1)
    .filter(([otherId, other]) => {
      if (targetOf(otherId) !== targetOf(id)) return false
      const isShared = pointsFromEnd(route).map((point) => isOnRoute(point, other))
      const partsAt = isShared.indexOf(false)
      const isTrunkShort = partsAt !== -1 && partsAt < SHORTEST_TRUNK_POINTS
      return isTrunkShort || (partsAt !== -1 && isShared.includes(true, partsAt))
    })
    .map(([otherId]) => `${id} with ${otherId}`))
}

/** Pairs of connections to different targets with stretches running along each other. */
function overlappingPairs(routes: Routes): string[] {
  const segments = [...routes].flatMap(([id, route]) => route.slice(1).map((to, index) => ({ id, from: route[index], to })))
  const liesOn = (first: (typeof segments)[number], second: (typeof segments)[number]) => (["x", "y"] as const).some((across) => {
    const along = across === "x" ? "y" : "x"
    const isInLine = [first.to, second.from, second.to].every((point) => Math.abs(point[across] - first.from[across]) < 1)
    const start = Math.max(Math.min(first.from[along], first.to[along]), Math.min(second.from[along], second.to[along]))
    const end = Math.min(Math.max(first.from[along], first.to[along]), Math.max(second.from[along], second.to[along]))
    return isInLine && end - start > 1
  })
  return segments.flatMap((first, index) => segments.slice(index + 1)
    .filter((second) => targetOf(first.id) !== targetOf(second.id) && liesOn(first, second))
    .map((second) => `${first.id} on ${second.id}`))
}

it("bundles a dense graph's connections by target and keeps them off all cards, before and after routing", async () => {
  const { cards, connections } = denseGraph()
  const rects = cards.map(({ position, width, height }) => ({ ...position, width, height }))
  const { result } = renderHook(() => useFrameRoutes(cards, connections, FRAME_PADDING))

  const expectBundledPastCards = () => {
    expect(result.current.size).toBe(connections.length)
    expect([...result.current].filter(([, route]) => !isClearOfCards(route, rects))).toEqual([])
    expect(unbundledPairs(result.current)).toEqual([])
  }
  expectBundledPastCards()
  const unrouted = result.current

  await waitFor(() => expect(result.current).not.toBe(unrouted))
  expectBundledPastCards()
  expect(overlappingPairs(result.current)).toEqual([])
})
