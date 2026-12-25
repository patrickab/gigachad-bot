// useConnectionRoutes against routers that answer when the test says so: what each change of a live diagram routes, and what is
// drawn while the answer is under way.
import { act, renderHook } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import type { RoutableNode } from "@/components/diagram/nestedNodes"
import { useConnectionRoutes, type DiagramConnection } from "@/components/diagram/useConnectionRoutes"
import type { Point, RouteCard, RouteInput, Routes } from "@/lib/domain/edgeRouting"
import type { RoutingRequest } from "@/lib/domain/edgeRoutingWorker"

interface PendingRouting { input: RouteInput, answer: (routes?: Routes) => Promise<void> }

const router = vi.hoisted(() => ({ pending: [] as unknown[] }))
const pending = router.pending as PendingRouting[]

vi.stubGlobal("Worker", class {
  onmessage: ((event: { data: unknown }) => void) | null = null
  postMessage({ id, input }: RoutingRequest) {
    const deliver = (routes: Routes) => this.onmessage?.({ data: { id, routes } })
    const isLoadCheck = input.edges.length === 0
    if (isLoadCheck) queueMicrotask(() => deliver(new Map()))
    else pending.push({ input, answer: (routes = routesOf(input)) => settle(() => deliver(routes)) })
  }
})

/** Runs `change` and all that follows from it. */
const settle = (change = () => {}) => act(async () => {
  change()
  await new Promise((resolve) => setTimeout(resolve))
})

/** Every route leaves its source's right side and enters its target's left one, over a lane at `LANE_Y`. */
const LANE_Y = -200
const routesOf = ({ cards, edges }: RouteInput): Routes => new Map(edges.map(({ id, source, target }) => {
  const [from, to] = [cards.find((card) => card.id === source)!, cards.find((card) => card.id === target)!]
  const [start, end] = [rightOf(from), leftOf(to)]
  return [id, [start, { x: start.x + 20, y: start.y }, { x: start.x + 20, y: LANE_Y }, { x: end.x - 20, y: LANE_Y }, { x: end.x - 20, y: end.y }, end]]
}))
const rightOf = (card: RouteCard): Point => ({ x: card.x + card.width, y: card.y + card.height / 2 })
const leftOf = (card: RouteCard): Point => ({ x: card.x, y: card.y + card.height / 2 })

const node = (id: string, x: number, y: number, extra: Partial<RoutableNode> = {}): RoutableNode =>
  ({ id, position: { x, y }, measured: { width: 200, height: 100 }, data: { compound: false }, ...extra })
/** A cart inside a shop, connected to a bank, which is connected to a mail server. */
const diagram = (shop: Point = { x: 0, y: 0 }, isDragging = false) => [
  node("shop", shop.x, shop.y, { data: { compound: true }, measured: { width: 300, height: 200 }, dragging: isDragging }),
  node("cart", 40, 40, { parentId: "shop" }),
  node("bank", 600, 0),
  node("mail", 600, 600),
]
const CONNECTIONS: DiagramConnection[] = [{ id: "cart->bank", source: "cart", target: "bank" }, { id: "bank->mail", source: "bank", target: "mail" }]

async function renderDiagram() {
  const hook = renderHook(({ nodes, connections }) => useConnectionRoutes(nodes, connections), { initialProps: { nodes: diagram(), connections: CONNECTIONS } })
  await settle()
  const show = (nodes: RoutableNode[], connections = CONNECTIONS) => hook.rerender({ nodes, connections })
  const ends = (id: string) => {
    const route = hook.result.current.routes!.get(id)!
    return [route[0], route[route.length - 1]]
  }
  return { result: hook.result, show, ends }
}
async function renderRouted() {
  const rendered = await renderDiagram()
  await takeRouting().answer()
  return rendered
}

const takeRouting = () => {
  expect(pending).toHaveLength(1)
  return pending.pop()!
}
const routedIds = ({ input }: PendingRouting) => input.edges.map(({ id }) => id)
/** The ends of cart->bank with the shop at `shop`. */
const cartToBank = (shop: Point) => [{ x: shop.x + 240, y: shop.y + 90 }, { x: 600, y: 50 }]

beforeEach(() => { pending.length = 0 })

it("has no routes until the first arrive, and routes nothing for a selection or an equal new list", async () => {
  const { result, show } = await renderDiagram()
  expect(result.current.routes).toBeNull()
  const first = takeRouting()
  expect(routedIds(first)).toEqual(["cart->bank", "bank->mail"])
  await first.answer()
  expect([...result.current.routes!.keys()]).toEqual(["cart->bank", "bank->mail"])

  show(diagram().map((item) => ({ ...item, selected: item.id === "bank" })), CONNECTIONS.map((item) => ({ ...item })))
  await settle()
  expect(pending).toHaveLength(0)
})

it("keeps a dragged container's line attached, showing late routes of the running drag, then routes all once at the drop", async () => {
  const { show, ends } = await renderRouted()

  show(diagram({ x: 10, y: 0 }, true))
  const firstOfDrag = takeRouting()
  for (let step = 2; step <= 20; step += 1) {
    show(diagram({ x: step * 10, y: step }, true))
    expect(ends("cart->bank")).toEqual(cartToBank({ x: step * 10, y: step }))
  }
  expect(routedIds(firstOfDrag)).toEqual(["cart->bank"])

  // Late, yet the newest there is: drawn, moved to where the card is by now
  const lowerLane = [...routesOf(firstOfDrag.input)].map(([id, points]) => [id, points.map(({ x, y }) => ({ x, y: y === LANE_Y ? -300 : y }))] as const)
  await firstOfDrag.answer(new Map(lowerLane))
  expect(ends("cart->bank")).toEqual(cartToBank({ x: 200, y: 20 }))
  // Of all the steps meanwhile only the last is routed
  const lastOfDrag = takeRouting()
  expect(lastOfDrag.input.cards.find(({ id }) => id === "shop")).toMatchObject({ x: 200, y: 20 })

  show(diagram({ x: 208, y: 24 }))
  expect(ends("cart->bank")).toEqual(cartToBank({ x: 208, y: 24 }))
  const drop = takeRouting()
  expect(routedIds(drop)).toEqual(["cart->bank", "bank->mail"])
  expect(drop.input.cards.map(({ id, x, y }) => [id, x, y])).toEqual([["shop", 208, 24], ["cart", 248, 64], ["bank", 600, 0], ["mail", 600, 600]])
  await drop.answer()
  expect(ends("cart->bank")).toEqual(cartToBank({ x: 208, y: 24 }))
  expect(pending).toHaveLength(0)
})

it("never shows a drag's route that arrives after the drop", async () => {
  const { result, show } = await renderRouted()
  show(diagram({ x: 10, y: 0 }, true))
  const late = takeRouting()
  show(diagram({ x: 16, y: 0 }))
  await takeRouting().answer()
  const settled = result.current.routes!.get("cart->bank")

  await late.answer(new Map([["cart->bank", [{ x: 0, y: 0 }, { x: 1, y: 0 }]]]))
  expect(result.current.routes!.get("cart->bank")).toEqual(settled)
})

it("never shows a full routing for cards that changed meanwhile", async () => {
  const { result, show, ends } = await renderDiagram()
  const outdated = takeRouting()
  show(diagram({ x: 80, y: 0 }))
  await outdated.answer()
  expect(result.current.routes).toBeNull()

  await takeRouting().answer()
  expect(ends("cart->bank")).toEqual(cartToBank({ x: 80, y: 0 }))
})

it("routes a bent connection at once beside the whole diagram, and keeps its last route until then", async () => {
  const { result, show } = await renderRouted()
  const lastRoute = result.current.routes!.get("cart->bank")
  const bent = (bend: number) => CONNECTIONS.map((connection) => connection.id === "cart->bank" ? { ...connection, bend } : connection)
  show(diagram(), bent(40))
  expect(result.current.routes!.get("cart->bank")).toEqual(lastRoute)

  const quick = pending.find((routing) => routedIds(routing).length === 1)!
  expect(quick.input.edges).toMatchObject([{ id: "cart->bank", bend: 40 }])
  // The bend moved on: the newest route stays drawn until the next
  show(diagram(), bent(60))
  await quick.answer()
  expect(result.current.routes!.has("cart->bank")).toBe(true)
})
