# `src/frontend/features/pi/planGraph`

The graph of the agent factory's plans, waves and tasks: what it shows, how it connects, the selected card's details.

The agent factory builds plans in waves (groups of coding tasks) and answers the plans of one brainstorm (their common planning record), with their waves and tasks, as one graph with their dependencies; the factory panel's Plans tab shows it here. The rules are pure and separate from the display parts.

The panel loads `PlanGraph.tsx` on demand through `LazyPlanGraph.ts`; it holds the selection, puts the details of the selected card into the shared details panel beside or below the drawing, and runs the owner's changes of a plan, keeping each plan's lock and refusal while other cards are selected. `planGraphModel.ts` decides which cards and connections are visible, what is known of a card, which plans a plan may still wait for and how a state reads to the owner, and `planGraphLayout.ts` gives visible cards their position and size, dependencies running from left to right. `PlanGraphSurface.tsx` hands that to the app's shared diagram surface, which draws it and holds the camera; it keeps which cards are open, so a new answer of the factory changes neither while cards are shown, and gives each `PlanGraphCard.tsx` all it shows, so that only cards whose content changed render again. `PlanGraphDetails.tsx` says everything about the selected card, leads to related cards and agents, and offers the changes the factory allows for a plan, showing a refusal as given.

## Boundaries

- Only `LazyPlanGraph.ts` may load `PlanGraph.tsx`: a static import puts React Flow and libavoid into the panel's bundle
- Canvas, camera, card frame, lines and the details panel's box come from `src/frontend/components/diagram`: what they lack is added there, not here

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)               | Loads the factory panel's plan graph only when it is first shown, and only in the browser. |
| [`PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)                     | The plan graph of the factory panel: the drawing of plans, waves and tasks with a details panel for the selected card. |
| [`PlanGraphCard.tsx`](planGraph/PlanGraphCard.tsx.md)             | Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures. |
| [`PlanGraphConnection.tsx`](planGraph/PlanGraphConnection.tsx.md) | Draws one connection of the plan graph, from a dependency to the card that waits for it. |
| [`PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)       | The content of the plan graph's details panel: what a selected plan, wave or task does, needs and allows. |
| [`PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)       | The plan graph's drawing: shows plans left to right, opens them in place, highlights what a selected card depends on. |
| [`StateDot.tsx`](planGraph/StateDot.tsx.md)                       | The coloured dot for the state of a plan, wave or task, shared by the plan graph's cards and details strip. |
| [`planGraphLayout.ts`](planGraph/planGraphLayout.ts.md)           | Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents. |
| [`planGraphModel.ts`](planGraph/planGraphModel.ts.md)             | The rules of the plan graph: which plans, waves and tasks are shown, what connects them, and how states are worded. |

## Imports from

- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../lib/factory-answers.md)

## Imported by

- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPlanGraph`](planGraph/LazyPlanGraph.ts.md#interface-LazyPlanGraph) | constant | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/LazyPlanGraph.ts:7-10` |
| [`PlanChanges`](planGraph/PlanGraphDetails.tsx.md#interface-PlanChanges) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:24` |

**`LazyPlanGraph`** · `src/frontend/features/pi/planGraph/LazyPlanGraph.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyPlanGraph
```

**`PlanChanges`** · `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:24` · interface · ×1 files · ×1 uses

```tsx
export interface PlanChanges
```
