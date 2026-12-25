# `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`

The plan graph's drawing: shows plans left to right, opens them in place, highlights what a selected card depends on.

Joins the steps that make the picture: the model decides which cards are visible and what they say, the layout places them, and the shared diagram parts route the connections and draw canvas, cards and lines. It keeps which cards are open and whether ended plans show, so a new answer of the factory changes neither.

Consumes:
- The factory's work graph, the plans to show and the selected card's id
- The shared diagram surface with its camera, line, connection routing and card nesting

Provides:
- The graph filling its parent's box, with plan counts, agents at work and the switch for ended plans in the surface's toolbar
- Reports of the selected card, and null when a press on the empty surface clears the selection; Escape is not handled here
- All a card shows as its node's `data`, the same object while its content is the same

Invariants:
- `factsById`, `shownPlanIds` and `onSelect` must keep their identity while unchanged: a new `onSelect` renders every card, the other two compute the graph again
- The node and edge type tables stay at module level: new ones per render would remount every card
- Nodes carry their measured size from the start, taken from the layout's constants, so the first frame is final
- Nodes stay in card order, contents right after their card: the Tab key walks them in this order
- The camera is told which card to hold before a card opens or closes or the ended switch turns, not after

State:
- The open cards and the ended switch, in memory per mounted surface; the camera belongs to the shared surface

Facts:
- A newly selected id whose card is hidden opens the cards that hold it, and turns the ended switch on for a folded ended plan; one in a plan outside `shownPlanIds` opens nothing
- Only a change of the selection does this: a new answer, or the selection the surface mounts with, opens nothing
- Selecting or focusing brings only an area of a closed card's size into view: an open card's whole frame can be larger than the box
- Lit are only the cards that a lit connection joins; frames and contents of the chain stay normal, all else is dimmed
- Selecting changes the emphasis of nearly every card, so it renders nearly all of them; it is the most expensive action of a large graph
- Times are words in the card's data, so a clock tick renders only the cards whose words change
- Switching ended plans holds the selected card in place; without one on the surface the graph is framed again
- A selected id without a visible card highlights and dims nothing
- In a toolbar narrower than 28rem the ended switch shows only the count and is marked while on, below 24rem the counts show sign and number only; the words stay for screen readers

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
