# `src/frontend/features/factory/panel/planGraph`

?

## Parent

- [`src/frontend/features/factory/panel/`](../panel.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)           | Loads the factory panel's plan graph only when it is first shown, and only in the browser. |
| [`PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)                 | The plan graph of the factory panel: the drawing of plans, waves and tasks with a details panel for the selected card. |
| [`PlanGraphCard.tsx`](planGraph/PlanGraphCard.tsx.md)         | Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures. |
| [`PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)   | Everything the plan graph knows of one node, for the page of its card. It offers the node's open decisions, links to… |
| [`PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)   | The plan graph's drawing: shows plans left to right, opens them in place, highlights what a card depends on |
| [`StateDot.tsx`](planGraph/StateDot.tsx.md)                   | The state dot in the plan graph's tones: each has a shape or sign besides its colour. |
| [`planGraphCrossings.ts`](planGraph/planGraphCrossings.ts.md) | Cuts plan graph connections at the borders of open cards, as routing joins only cards of one frame, and joins the… |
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
