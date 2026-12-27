# `src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`

The plan graph's drawing: shows plans left to right, opens them in place, highlights what a selected card depends on.

Joins the steps that make the picture: the model decides which cards are visible and what they say, the layout places them, and the shared diagram parts route the connections and draw canvas, cards and lines. It keeps what is open and whether ended and parked plans show, so a new answer of the factory closes nothing the owner opened.

Consumes:
- The factory's work graph, the plans to show and the selected card's id
- The ended plans whose waves the work graph lacks, with a function that loads one
- The shared diagram surface with its camera, line, connection routing and card nesting
- The split of connections at the borders of open cards, since the shared routing joins only cards of the same frame

Provides:
- The graph filling its parent's box, with plan counts, agents at work and a switch each for ended and parked plans in the surface's toolbar
- Reports of the selected card, and null when a press on the empty surface clears the selection; Escape is not handled here
- All a card shows as its node's `data`, the same object while its content is the same
- Opening an ended plan that is not loaded loads it; its card stays closed until the waves arrive, then opens

Invariants:
- `factsById`, `shownPlanIds` and `onSelect` must keep their identity while unchanged: a new `onSelect` renders every card, the other two compute the graph again
- The node and edge type tables stay at module level: new ones per render would remount every card
- Nodes carry their measured size from the start, taken from the layout's constants, so the first frame is final
- Nodes stay in card order, contents right after their card: the Tab key walks them in this order
- The camera is told which card to hold before a card opens or closes or a switch turns, not after
- The card actions stay the same object across answers, so toggling looks the pressed node up through a ref
- Edges of the selected card's chain come last in the list: they are painted on top of stretches shared with dimmed ones

State:
- The open keys, the ended and parked switches and why loads of opened plans failed, in memory per mounted surface; the camera belongs to the shared surface

Facts:
- The waves of one plan open and close together: they share one open key, so a wave from a later answer is open too; every other card has its own
- A newly selected id whose card is hidden opens the cards that hold it (inside a wave: all waves of its plan), and turns on the switch of its plan if that is a folded ended or a parked one; one in a plan outside `shownPlanIds` opens nothing
- Only a change of the selection does this: a new answer, or the selection the surface mounts with, opens nothing, so parking the selected plan hides its card and leaves the switch off
- While the plan opened last loads, the camera is told to hold its card again after every drawing: each drawing uses a hold up, and the waves can come after any of them
- A selected card that is not drawn yet, such as a wave of a plan still loading, is brought into view once it is drawn
- Parked plans add nothing to the agent count of the toolbar
- Selecting or focusing brings only an area of a closed card's size into view: an open card's whole frame can be larger than the box
- Lit are only the cards that a lit connection joins; frames and contents of the chain stay normal, all else is dimmed
- Selecting changes the emphasis of nearly every card, so it renders nearly all of them; it is the most expensive action of a large graph
- Times are words in the card's data, so a clock tick renders only the cards whose words change
- Turning a switch holds the selected card in place; without one on the surface the graph is framed again
- A selected id without a visible card highlights and dims nothing
- In a toolbar narrower than 28rem a switch shows only the count and kind and is marked while on, below 24rem the counts show sign and number only; the words stay for screen readers

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/diagram/DiagramLine.tsx`](../../../../components/diagram/DiagramLine.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../../../../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/diagram/nestedNodes.ts`](../../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](../UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](planGraphCrossings.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraphSurface`](#interface-PlanGraphSurface) | function | ×1 | ×1 | The plans of `shownPlanIds` as a graph; fills its parent's box. | `src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx:72-175` |

<a id="interface-PlanGraphSurface"></a>

**`PlanGraphSurface`** · `src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx:72-175` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphSurface({ work, shownPlanIds, factsById, nowMs, selectedId, onSelect, unloadedPlans = null }: PlanGraphSurfaceProps): ReactElement
```

The plans of `shownPlanIds` as a graph; fills its parent's box.
