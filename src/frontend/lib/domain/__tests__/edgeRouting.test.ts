// @vitest-environment node
// Tests of connection routing (../edgeRouting.ts, ../edgeRoutingWorker.ts) with the real libavoid library.
import { fileURLToPath } from "node:url"
import { beforeAll, describe, expect, it } from "vitest"
import { bendPoint, edgeAttachments, type Point, type RouteCard } from "@/lib/domain/edgeRouting"
import { loadLibrary, routeEdges } from "@/lib/domain/edgeRoutingWorker"

const card = (id: string, x: number, y: number, extra: Partial<RouteCard> = {}): RouteCard =>
  ({ id, x, y, width: 200, height: 100, parent: null, compound: false, ...extra })

/** Whether any segment of the route passes through the inside of `rect`. */
function crosses(route: Point[], rect: RouteCard): boolean {
  return route.slice(1).some((to, index) => {
    const from = route[index]
    return Math.max(from.x, to.x) > rect.x && Math.min(from.x, to.x) < rect.x + rect.width
      && Math.max(from.y, to.y) > rect.y && Math.min(from.y, to.y) < rect.y + rect.height
  })
}

describe("routeEdges", () => {
  beforeAll(async () => {
    await loadLibrary(fileURLToPath(new URL("../../../node_modules/libavoid-js/dist/libavoid.wasm", import.meta.url)))
  })

  it("routes around cards a connection does not join, including a card right between its ends", () => {
    const cards = [card("top", 0, 0), card("middle", 0, 200), card("bottom", 0, 400)]
    const route = routeEdges(cards, [{ id: "e", source: "top", target: "bottom", bend: 0 }])!.get("e")!
    expect(crosses(route, cards[1])).toBe(false)
    // It leaves and arrives on the cards' borders.
    expect(route[0].y === 100 || route[0].x === 0 || route[0].x === 200).toBe(true)
  })

  it("leaves right and enters left in the rightward style, also around a tall card in between", () => {
    const cards = [card("source", 0, 200), card("between", 300, -200, { height: 900 }), card("target", 600, 200)]
    const style = { sides: "rightward", clearance: 10, nudgeGap: 6 } as const
    const route = routeEdges(cards, [{ id: "e", source: "source", target: "target", bend: 0 }], style)!.get("e")!
    expect([route[0].x, route[route.length - 1].x]).toEqual([200, 600])
    expect(crosses(route, cards[1])).toBe(false)
  })

  it("crosses other lines in the rightward style instead of running back around the card it leaves", () => {
    // A wave of the plan graph: 12 tasks that two tasks two columns on wait for, and a few the column between
    const task = (id: string, column: number, row: number) => card(id, column * 304, row * 136, { width: 256, height: 112 })
    const sources = Array.from({ length: 12 }, (_, row) => task(`source${row}`, 0, row))
    const between = [task("between0", 1, 10), task("between1", 1, 11)]
    const targets = [task("target0", 2, 10), task("target1", 2, 11)]
    const links = [
      ...sources.flatMap((source) => targets.map((target) => [source, target])),
      [sources[2], between[0]], ...sources.slice(9).map((source) => [source, between[1]]),
    ]
    const edges = links.map(([source, target]) => ({ id: `${source.id} ${target.id}`, source: source.id, target: target.id, bend: 0 }))
    const style = { sides: "rightward", clearance: 10, nudgeGap: 6 } as const
    const routes = routeEdges([...sources, ...between, ...targets], edges, style)!
    const leftmost = Math.min(...[...routes.values()].flatMap((route) => route.map((point) => point.x)))
    expect(leftmost).toBe(256)
  })

  it("never runs two connections along the same stretch, even when they cross different frames", () => {
    // The canvas sync view as LikeC4 lays it out: three frames, nine connections.
    const at = (id: string, x: number, y: number, width: number, height: number, compound = false): RouteCard =>
      ({ id, x, y, width, height, compound, parent: id.includes(".") ? id.split(".")[0] : null })
    const cards = [
      at("app", 438, -3, 408, 276, true), at("app.canvasClient", 470, 61, 343, 180),
      at("backend", 439, 329, 981, 284, true), at("backend.broker", 1056, 393, 323, 180), at("backend.canvas", 479, 393, 326, 180),
      at("database", 8, 661, 1268, 607, true), at("database.documents", 48, 725, 320, 180), at("database.mutations", 478, 725, 328, 180),
      at("database.changes", 916, 725, 320, 180), at("database.notify", 916, 1048, 320, 180),
    ]
    const edges = [
      ["app.canvasClient", "backend.canvas"], ["backend.canvas", "app.canvasClient"], ["backend.broker", "backend.canvas"],
      ["backend.canvas", "database.documents"], ["backend.canvas", "database.mutations"], ["backend.canvas", "database.changes"],
      ["backend.broker", "database.changes"], ["database.notify", "backend.broker"], ["database.changes", "database.notify"],
    ].map(([source, target]) => ({ id: `${source}->${target}`, source, target, bend: 0 }))
    const routes = routeEdges(cards, edges)!
    expect(routes.size).toBe(edges.length)
    const segments = (route: Point[]) => route.slice(1).map((to, index) => [route[index], to] as const)
    const shared = (a: readonly [Point, Point], b: readonly [Point, Point]) =>
      (a[0].y === a[1].y && b[0].y === b[1].y && a[0].y === b[0].y
        && Math.min(Math.max(a[0].x, a[1].x), Math.max(b[0].x, b[1].x)) > Math.max(Math.min(a[0].x, a[1].x), Math.min(b[0].x, b[1].x)))
      || (a[0].x === a[1].x && b[0].x === b[1].x && a[0].x === b[0].x
        && Math.min(Math.max(a[0].y, a[1].y), Math.max(b[0].y, b[1].y)) > Math.max(Math.min(a[0].y, a[1].y), Math.min(b[0].y, b[1].y)))
    const all = [...routes.values()]
    all.forEach((a, i) => all.slice(i + 1).forEach((b) => {
      for (const one of segments(a)) for (const other of segments(b)) expect(shared(one, other)).toBe(false)
    }))
  })

  it("keeps parallel connections between the same cards apart", () => {
    const cards = [card("a", 0, 0), card("b", 400, 300)]
    const routes = routeEdges(cards, [{ id: "1", source: "a", target: "b", bend: 0 }, { id: "2", source: "a", target: "b", bend: 0 }])!
    expect(routes.get("1")).not.toEqual(routes.get("2"))
    expect(routes.get("1")![0]).not.toEqual(routes.get("2")![0])
  })

  it("passes a bent connection through its bend point", () => {
    const cards = [card("a", 0, 0), card("b", 600, 0)]
    const through = bendPoint(cards[0], cards[1], 150)
    const route = routeEdges(cards, [{ id: "e", source: "a", target: "b", bend: 150 }])!.get("e")!
    const onRoute = route.slice(1).some((to, index) => {
      const from = route[index]
      return Math.min(from.x, to.x) <= through.x && through.x <= Math.max(from.x, to.x) && Math.min(from.y, to.y) <= through.y && through.y <= Math.max(from.y, to.y)
    })
    expect(onRoute).toBe(true)
  })
})

describe("edgeAttachments", () => {
  const cards = [
    card("left", 0, 0, { width: 100, height: 60 }),
    card("right", 300, 0, { width: 100, height: 60 }),
    card("below", 300, 300, { width: 100, height: 60 }),
  ]
  const edge = (id: string, source: string, target: string) => ({ id, source, target })

  it("gives connections sharing a card side their own slot on it", () => {
    // A lone connection still leaves from the side midpoint.
    const single = edgeAttachments(cards, [edge("a", "left", "right")])
    expect(single.get("a")).toEqual({
      source: { x: 100, y: 30, position: "right" },
      target: { x: 300, y: 30, position: "left" },
    })

    // Two connections between the same pair share a side, so they split it.
    const pair = edgeAttachments(cards, [edge("a", "left", "right"), edge("b", "left", "right")])
    expect(pair.get("a")!.source.y).not.toBe(pair.get("b")!.source.y)
    for (const attachment of pair.values()) {
      expect(attachment.source.x).toBe(100)
      expect(attachment.source.y).toBeGreaterThan(0)
      expect(attachment.source.y).toBeLessThan(60)
    }

    // Connections leaving different sides keep the midpoint of their own side.
    const fanned = edgeAttachments(cards, [edge("a", "left", "right"), edge("b", "left", "below")])
    expect(fanned.get("a")!.source).toEqual({ x: 100, y: 30, position: "right" })
    expect(fanned.get("b")!.source).toEqual({ x: 50, y: 60, position: "bottom" })
  })
})
