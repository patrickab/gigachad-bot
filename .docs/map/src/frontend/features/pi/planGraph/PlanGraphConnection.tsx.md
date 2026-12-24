# `src/frontend/features/pi/planGraph/PlanGraphConnection.tsx`

Draws one connection of the plan graph, from a dependency to the card that waits for it.

Consumes:
- A finished route in absolute coordinates from the drawing surface
- The `.plan-graph-connection` styles in `app/globals.css`, which hold its looks and motion

Provides:
- A React Flow edge with two independent signs: the line tells whether the dependency is fulfilled, dots tell that its source is running

Facts:
- React Flow's own end points are ignored: where the line meets a card follows from the route
- The arrow head takes its direction from the route's last two points, so a route needs at least two

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraphConnection`](#interface-PlanGraphConnection) | constant | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/PlanGraphConnection.tsx:17-28` |
| [`PlanGraphConnectionEdge`](#interface-PlanGraphConnectionEdge) | type | ×1 | ×3 | `emphasis`: whether the connection is on the selected card's chain; "none" without a selection. | `src/frontend/features/pi/planGraph/PlanGraphConnection.tsx:10-15` |

<a id="interface-PlanGraphConnection"></a>

**`PlanGraphConnection`** · `src/frontend/features/pi/planGraph/PlanGraphConnection.tsx:17-28` · constant · ×1 files · ×1 uses

```tsx
export const PlanGraphConnection
```

<a id="interface-PlanGraphConnectionEdge"></a>

**`PlanGraphConnectionEdge`** · `src/frontend/features/pi/planGraph/PlanGraphConnection.tsx:10-15` · type · ×1 files · ×3 uses

```tsx
export type PlanGraphConnectionEdge
```

`emphasis`: whether the connection is on the selected card's chain; "none" without a selection.
