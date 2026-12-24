# `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`

The drawing surface of the plan graph: shows plans left to right, opens them in place, pans and zooms.

Joins the steps that make the picture: the model decides which cards are visible, the layout places them, the shared diagram code routes the connections, and React Flow draws the result read-only. It also controls the camera, so that cards do not jump away while data changes.

Consumes:
- The factory's work graph, the plans to show and the selected card's id
- The shared connection routing and card nesting of the diagram components

Provides:
- The graph filling its parent's box, with a switch for ended plans and a button that fits all into view
- Reports of the selected card, and null when a press on the empty surface or Escape clears the selection

Invariants:
- Once framed, new data and a resized box leave the camera alone; it moves for a selected or keyboard-focused card, on opening or closing cards, on the ended switch and on request
- The node and edge type tables stay at module level: new ones per render would remount every card
- Nodes carry their measured size from the start, taken from the layout's constants, so the first frame is final
- Nodes stay in card order, contents right after their card: the Tab key walks them in this order

State:
- The open cards, the ended switch and the camera, in memory per mounted surface

Facts:
- React Flow mounts only once the box has a size and there is a card: mounted inside a hidden panel it would frame nothing
- Opening a card shifts the camera by as much as the layout moved that card, so it stays under the pointer
- Switching ended plans holds the selected card in place; without one on the surface the graph is framed again
- The first view does not go below a readable zoom; what does not fit has to be panned to
- A connection without a route yet is not drawn
- A selected id without a visible card highlights and dims nothing

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphConnection.tsx`](PlanGraphConnection.tsx.md)
- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraphSurface`](#interface-PlanGraphSurface) | function | ×1 | ×1 | The plans of `shownPlanIds` as a graph; fills its parent's box. | `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx:53-124` |

<a id="interface-PlanGraphSurface"></a>

**`PlanGraphSurface`** · `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx:53-124` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphSurface({ work, shownPlanIds, factsById, nowMs, selectedId, onSelect }: PlanGraphSurfaceProps): ReactElement
```

The plans of `shownPlanIds` as a graph; fills its parent's box.
