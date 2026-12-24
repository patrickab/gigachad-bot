# `src/frontend/features/pi/planGraph/PlanGraphConnection.tsx`

A connection of the plan graph as a React Flow edge, from a dependency to the card waiting for it.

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
