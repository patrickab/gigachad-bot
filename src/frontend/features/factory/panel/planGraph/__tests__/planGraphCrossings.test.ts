// Connections between waves of different open plans as the surface draws them: placed by the real layout and routed in pieces by the
// real library, behind a stand-in for the browser's worker.
import path from "node:path"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { useFrameRoutes } from "@/components/diagram/useConnectionRoutes"
import { isClearOfCards, type Point, type Routes } from "@/lib/domain/edgeRouting"
import { answerRequest, loadRouting, type RoutingRequest } from "@/lib/domain/libavoidRouting"
import { joinPieces, splitAtBorders } from "../planGraphCrossings"
import { FRAME_HEADER_HEIGHT, FRAME_PADDING, layoutPlanGraph, type LayoutCard, type PlacedCard } from "../planGraphLayout"

const router = vi.hoisted(() => ({ routedPieceIds: new Set<string>() }))

vi.stubGlobal("Worker", class {
  onmessage: ((event: { data: unknown }) => void) | null = null
  postMessage(request: RoutingRequest) {
    void answerRequest(request).then((data) => {
      act(() => this.onmessage?.({ data }))
      data.routes?.forEach((_route, id) => router.routedPieceIds.add(id))
    })
  }
})

beforeAll(async () => { await loadRouting(path.resolve(__dirname, "../../../../../node_modules/libavoid-js/dist/libavoid.wasm")) })
afterEach(() => {
  cleanup()
  router.routedPieceIds.clear()
})

const closed = (ids: string[], parent: string | null = null): LayoutCard[] => ids.map((id) => ({ id, parent, isOpen: false }))
const open = (id: string): LayoutCard => ({ id, parent: null, isOpen: true })
const connection = (source: string, target: string) => ({ id: `${source}->${target}`, source, target })

/** `ui` waits for `api`; `a1` and `u2` have another wave between them and the border, `a1` and `a2` are level. */
const CARDS = [
  open("api"), ...closed(["a1", "a2", "a3"], "api"), open("ui"), ...closed(["u1", "u2", "u3"], "ui"), ...closed(["later"]),
]
const CONNECTIONS = [
  connection("a1", "a2"), connection("u1", "u2"),
  connection("a1", "u1"), connection("a2", "u1"), connection("a1", "u2"), connection("a3", "u3"), connection("u2", "later"),
]

const cards = layoutPlanGraph(CARDS, CONNECTIONS)
const cardOf = (id: string) => cards.find((card) => card.id === id)!
const rectOf = ({ position, width, height }: PlacedCard) => ({ ...position, width, height })
const headerOf = (card: PlacedCard) => ({ ...rectOf(card), height: FRAME_HEADER_HEIGHT })

/** The lines as first drawn and once the library routed them. */
async function drawnRoutes(): Promise<{ first: Routes; routed: Routes }> {
  const { cards: routable, pieces, pieceIdsByConnection } = splitAtBorders(cards, CONNECTIONS)
  const { result } = renderHook(() => useFrameRoutes(routable, pieces, FRAME_PADDING))
  const first = result.current
  await waitFor(() => expect(router.routedPieceIds).toEqual(new Set(pieces.map(({ id }) => id))))
  return { first: joinPieces(pieceIdsByConnection, first), routed: joinPieces(pieceIdsByConnection, result.current) }
}

describe.each(["first", "routed"] as const)("connections through the borders of open plans, as %s", (stage) => {
  it("are all drawn, meet their cards' sides and keep clear of every other wave and of the plans' headers", async () => {
    const routes = (await drawnRoutes())[stage]
    expect([...routes.keys()].toSorted()).toEqual(CONNECTIONS.map(({ id }) => id).toSorted())

    const waves = cards.filter((card) => card.parent !== null)
    const obstacles = [...waves.map(rectOf), headerOf(cardOf("api")), headerOf(cardOf("ui"))]
    for (const { id, source, target } of CONNECTIONS) {
      const route: Point[] = routes.get(id)!
      const [from, to] = [cardOf(source), cardOf(target)]
      expect(route[0].x, id).toBeCloseTo(from.position.x + from.width, 1)
      expect(route[0].y > from.position.y && route[0].y < from.position.y + from.height, id).toBe(true)
      expect(route.at(-1), id).toEqual({ x: to.position.x, y: to.position.y + to.height / 2 })
      expect(isClearOfCards(route, obstacles), id).toBe(true)
    }
  })
})
