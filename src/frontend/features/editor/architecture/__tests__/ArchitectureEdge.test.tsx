// Where a connection runs while libavoid has no route for it: through its saved bend, by right angles, without turning back.
import { render } from "@testing-library/react"
import { ReactFlowProvider, type EdgeProps } from "@xyflow/react"
import { describe, expect, it } from "vitest"
import { bendPoint, edgeAttachments, type Point, type RouteCard } from "@/lib/domain/edgeRouting"
import { ArchitectureEdge, EdgeGeometryContext } from "../ArchitectureEdge"
import type { GraphFlowEdge } from "../architectureFlow"

const card = (id: string, x: number, y: number): RouteCard => ({ id, x, y, width: 200, height: 100, parent: null, compound: false })
const edge = { id: "a->b", source: "a", target: "b" }

/** The corners and ends of an elbow path, read back from its `M`, `L` and `Q` commands. */
function drawnPoints(source: RouteCard, target: RouteCard, bend: number): Point[] {
  const cards = [source, target]
  const { container } = render(
    <ReactFlowProvider>
      <EdgeGeometryContext.Provider value={{ edgeStyle: "elbow", cards: new Map(cards.map((item) => [item.id, item])), attachments: edgeAttachments(cards, [edge]), routes: null, bendPreview: null }}>
        <svg><ArchitectureEdge {...{ ...edge, data: { ...edge, relations: [], path: { bend } } } as unknown as EdgeProps<GraphFlowEdge>} /></svg>
      </EdgeGeometryContext.Provider>
    </ReactFlowProvider>,
  )
  const path = container.querySelector(".diagram-line-stroke")!.getAttribute("d")!
  const commands = [...path.matchAll(/([MLQ]) (\S+) (\S+)/g)].map(([, command, x, y]) => ({ command, x: Number(x), y: Number(y) }))
  return commands.filter(({ command }, index) => command !== "L" || index === commands.length - 1).map(({ x, y }) => ({ x, y }))
}

const legsOf = (points: Point[]) => points.slice(1).map((to, index) => ({ from: points[index], to }))
const isOnLeg = ({ x, y }: Point, { from, to }: { from: Point, to: Point }) =>
  Math.abs(Math.hypot(x - from.x, y - from.y) + Math.hypot(to.x - x, to.y - y) - Math.hypot(to.x - from.x, to.y - from.y)) < 0.01

describe("an unrouted connection with a saved bend", () => {
  it.each([
    ["side by side", card("b", 500, 0), 150],
    ["side by side, bent the other way", card("b", 500, 0), -150],
    ["below each other", card("b", 0, 400), 180],
    ["diagonal", card("b", 500, 300), 60],
    ["diagonal, bent past the target", card("b", 500, 300), -400],
  ])("passes its bend: %s", (_name, target, bend) => {
    const source = card("a", 0, 0)
    const legs = legsOf(drawnPoints(source, target, bend))
    const via = bendPoint(source, target, bend)
    expect(legs.some((leg) => isOnLeg(via, leg))).toBe(true)
    for (const { from, to } of legs) expect(Math.min(Math.abs(from.x - to.x), Math.abs(from.y - to.y))).toBeLessThan(0.01)
    for (const [index, { from, to }] of legs.slice(1).entries()) {
      const before = legs[index]
      const isTurningBack = (before.to.x - before.from.x) * (to.x - from.x) + (before.to.y - before.from.y) * (to.y - from.y) < -0.01
      expect(isTurningBack).toBe(false)
    }
  })
})
