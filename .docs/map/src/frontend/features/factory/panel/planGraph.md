# `src/frontend/features/factory/panel/planGraph`

The factory panel's graph of plans, waves and tasks, showing what waits for what, with details for each card.

It draws the agent factory's work as a picture: plans run left to right by their dependencies, and a card opens in place to show what it holds. The factory panel hands it the work graph (plans, waves, tasks and their links) and the user's open decisions, which can be answered from the selected card's details.

The panel loads the graph through LazyPlanGraph.ts when it is first shown; PlanGraph.tsx then keeps the selection, runs changes of a plan and puts the details beside or below the drawing. For the drawing, planGraphModel.ts picks the visible cards and their words, planGraphLayout.ts places them from fixed sizes, planGraphCrossings.ts splits connections at the borders of open cards, and the shared diagram parts route and draw. What is open and which switches are on stays in memory of the mounted PlanGraphSurface.tsx, so a new answer of the factory closes nothing; a failed load of an ended plan is told on its card and can be retried.

## Boundaries

- Code outside imports the graph through LazyPlanGraph.ts: a static import would pull the diagram libraries into the panel's bundle (LazyPlanGraph.ts)
- Parents, dependencies and states are taken from the work graph as given, not derived from other parts of the factory's answer (planGraphModel.ts)

## Where to change

- What a card, a count or a detail says, or the tone it has: `src/frontend/features/factory/panel/planGraph/planGraphModel.ts`
- What opens or comes into view on a selection, and how the camera holds a card: `src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`
- Show more on a card, or change its size or number of text lines: `src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`, `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`
- How connections run into or out of an open card: `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`
- Answering decisions or changing a plan from the selected card: `src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`, `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`

## Parent

- [`src/frontend/features/factory/panel/`](../panel.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)           | Loads the factory panel's plan graph only when it is first shown, and only in the browser. |
| [`PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)                 | The plan graph of the factory panel: the drawing of plans, waves and tasks with a details panel for the selected card. |
| [`PlanGraphCard.tsx`](planGraph/PlanGraphCard.tsx.md)         | Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures. |
| [`PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)   | Details of one plan, wave or task of the plan graph: state, blockers, progress, cost, links and agents |
| [`PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)   | The plan graph's drawing: shows plans left to right, opens them in place, highlights what a card depends on |
| [`StateDot.tsx`](planGraph/StateDot.tsx.md)                   | The coloured state mark of the plan graph, with a distinct shape or sign per state |
| [`planGraphCrossings.ts`](planGraph/planGraphCrossings.ts.md) | Lets plan graph connections cross the borders of open cards by routing them in pieces and joining the routes |
| [`planGraphLayout.ts`](planGraph/planGraphLayout.ts.md)       | Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents. |
| [`planGraphModel.ts`](planGraph/planGraphModel.ts.md)         | Turns the factory's work graph into the plan graph's cards, connections, facts and words |

## Imports from

- [`src/frontend/components/diagram/`](../../../components/diagram.md)
- [`src/frontend/components/ui/`](../../../components/ui.md)
- [`src/frontend/features/factory/panel/`](../panel.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../../lib/factory-answers.md)

## Imported by

- [`src/frontend/features/factory/panel/`](../panel.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPlanGraph`](planGraph/LazyPlanGraph.ts.md#interface-LazyPlanGraph) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:6-9` |
| [`KIND_LABELS`](planGraph/PlanGraphDetails.tsx.md#interface-KIND_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:19` |
| [`PlanGraphDetails`](planGraph/PlanGraphDetails.tsx.md#interface-PlanGraphDetails) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:40-76` |
| [`nodeFacts`](planGraph/planGraphModel.ts.md#interface-nodeFacts) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:260-303` |
| [`pathTo`](planGraph/planGraphModel.ts.md#interface-pathTo) | function | ×1 | ×1 | The item and all that hold it, the outermost first. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:75-79` |
| [`withLinkedPlans`](planGraph/planGraphModel.ts.md#interface-withLinkedPlans) | function | ×1 | ×1 | The plan and those it or its parts are linked to directly, in either direction. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:82-88` |

**`LazyPlanGraph`** · `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyPlanGraph
```

**`KIND_LABELS`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const KIND_LABELS: Record<WorkKind, string>
```

**`PlanGraphDetails`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:40-76` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({
  work, node, factsById, nowMs, onSelect, renderDecisions, hasTitle = true, unloadedPart = null,
}: PlanGraphDetailsProps): ReactElement
```

**`nodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:260-303` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
  settledPlans: SettledPlans = NO_SETTLED_PLANS,
): ReadonlyMap<string, NodeFacts>
```

**`pathTo`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:75-79` · function · ×1 files · ×1 uses

```ts
export function pathTo<Item extends Nested>(id: string | null, itemById: ReadonlyMap<string, Item>): Item[]
```

The item and all that hold it, the outermost first.

**`withLinkedPlans`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:82-88` · function · ×1 files · ×1 uses

```ts
export function withLinkedPlans(work: WorkGraph, planId: string): string[]
```

The plan and those it or its parts are linked to directly, in either direction.
