// A connection of the plan graph as a React Flow edge, from a dependency to the card waiting for it.
// - Drawn along the route the surface hands over in absolute coordinates; React Flow's own end points are ignored
// - Two independent signs: the line says whether the dependency is fulfilled (solid or dashed), dots travel along it while its source runs
// - Looks and motion live in app/globals.css (`.plan-graph-connection`); without motion the dots stand still and still mark a running source
import { memo } from "react"
import type { Edge, EdgeProps } from "@xyflow/react"
import { CORNER_RADIUS, arrowHeadPath, roundedPath, type Point } from "@/lib/domain/edgeRouting"

/** `emphasis`: whether the connection is on the selected card's chain; "none" without a selection. */
export type PlanGraphConnectionEdge = Edge<{
  route: Point[]
  isFulfilled: boolean
  isMoving: boolean
  emphasis: "none" | "lit" | "dimmed"
}, "plan-graph-connection">

export const PlanGraphConnection = memo(function PlanGraphConnection({ data }: EdgeProps<PlanGraphConnectionEdge>) {
  if (!data) return null
  const { route, isFulfilled, isMoving, emphasis } = data
  const path = roundedPath(route, CORNER_RADIUS)
  return (
    <g className="plan-graph-connection" data-fulfilled={isFulfilled} data-emphasis={emphasis}>
      <path className="plan-graph-connection-line" d={path} />
      {isMoving && <path className="plan-graph-connection-dots" d={path} />}
      <path className="plan-graph-connection-arrow" d={arrowHeadPath(route[route.length - 1], route[route.length - 2])} />
    </g>
  )
})
