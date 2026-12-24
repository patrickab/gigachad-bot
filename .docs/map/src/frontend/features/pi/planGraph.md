# `src/frontend/features/pi/planGraph`

The graph of the agent factory's plans, waves and tasks: what it shows, how it connects, the selected card's details.

The agent factory builds plans in waves (groups of coding tasks) and answers all of them as one graph with their dependencies; the factory panel's Plans tab shows it here. The rules are pure and separate from the display parts, which only draw their answers.

The panel loads `PlanGraph.tsx` on demand through `LazyPlanGraph.ts`; it holds the selection and puts the details of the selected card beside or below the drawing. `planGraphModel.ts` decides which cards and connections are visible, what belongs to a highlighted card, which plans a plan may still wait for and how a state reads to the owner, and `planGraphLayout.ts` gives visible cards their position and size, dependencies running from left to right. `PlanGraphSurface.tsx` draws that as a surface to pan and zoom; it keeps which cards are open and where the camera stands, so a new answer of the factory changes neither. `PlanGraphDetails.tsx` lets the owner approve a plan or change its links; it hands each change to its caller and shows the factory's refusal as given, and stays mounted until the change is accepted.

## Boundaries

- Only `LazyPlanGraph.ts` may load `PlanGraph.tsx`: a static import puts React Flow and libavoid into the panel's bundle

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)               | The plan graph's client-only entry point, loaded on first render. |
| [`PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)                     | The plan graph of the factory panel: the drawing surface and the details strip of the selected card, beside it or below… |
| [`PlanGraphCard.tsx`](planGraph/PlanGraphCard.tsx.md)             | A card of the plan graph as a React Flow node: one look for plans, waves and tasks, closed as a box, open as the header… |
| [`PlanGraphConnection.tsx`](planGraph/PlanGraphConnection.tsx.md) | A connection of the plan graph as a React Flow edge, from a dependency to the card waiting for it. |
| [`PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)       | The strip of the plan graph's selected card: what the card may shorten in full, its links in both directions, and for a… |
| [`PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)       | The plan graph's drawing surface: plans from left to right, each opening in place into its waves and tasks, on a… |
| [`StateDot.tsx`](planGraph/StateDot.tsx.md)                       | The dot of a node's state in the plan graph, shared by the card and the details strip so that a state has one colour. |
| [`planGraphLayout.ts`](planGraph/planGraphLayout.ts.md)           | Places the cards of the plan graph (plans, their waves, their tasks): dependencies run left to right, an open card… |
| [`planGraphModel.ts`](planGraph/planGraphModel.ts.md)             | The plan graph's model: what of the factory's `work` graph (lib/domain/workGraph.ts) is drawn, and what belongs to a… |

## Imports from

- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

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
