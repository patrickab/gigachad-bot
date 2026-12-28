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
| [`PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)   | What the plan graph knows of a node, on the page of its card (../FactoryItemPage): everything the card leaves out in… |
| [`PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)   | The plan graph's drawing: shows plans left to right, opens them in place, highlights what a card depends on |
| [`StateDot.tsx`](planGraph/StateDot.tsx.md)                   | The shared state dot in the plan graph's tones, for the card, the toolbar and the details, so that a state has one look. |
| [`planGraphCrossings.ts`](planGraph/planGraphCrossings.ts.md) | Leads the plan graph's connections through the borders of open cards: a wave can wait for a wave of another plan, while… |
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
| [`LazyPlanGraph`](planGraph/LazyPlanGraph.ts.md#interface-LazyPlanGraph) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:7-10` |
| [`KIND_LABELS`](planGraph/PlanGraphDetails.tsx.md#interface-KIND_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:27` |
| [`PlanGraphDetails`](planGraph/PlanGraphDetails.tsx.md#interface-PlanGraphDetails) | function | ×1 | ×1 | The node's details, most pressing first. | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:56-93` |
| [`nodeFacts`](planGraph/planGraphModel.ts.md#interface-nodeFacts) | function | ×1 | ×1 | The facts of every node of `work`; the figures of a node missing in the graph are unknown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:278-320` |
| [`pathTo`](planGraph/planGraphModel.ts.md#interface-pathTo) | function | ×1 | ×1 | The item and all that hold it, the outermost first; empty for an unknown id. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:87-91` |
| [`withLinkedPlans`](planGraph/planGraphModel.ts.md#interface-withLinkedPlans) | function | ×1 | ×1 | The plan and those it or its parts are linked to directly, in either direction. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:94-100` |

**`LazyPlanGraph`** · `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:7-10` · constant · ×2 files · ×2 uses

```ts
export const LazyPlanGraph
```

**`KIND_LABELS`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:27` · constant · ×1 files · ×1 uses

```tsx
export const KIND_LABELS: Record<WorkKind, string>
```

**`PlanGraphDetails`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:56-93` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({
  work, node, factsById, nowMs, onSelect, renderDecisions, hasTitle = true, unloadedPart = null,
}: PlanGraphDetailsProps): ReactElement
```

The node's details, most pressing first.

**`nodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:278-320` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
  settledPlans: SettledPlans = NO_SETTLED_PLANS,
): ReadonlyMap<string, NodeFacts>
```

The facts of every node of `work`; the figures of a node missing in the graph are unknown.

**`pathTo`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:87-91` · function · ×1 files · ×1 uses

```ts
export function pathTo<Item extends Nested>(id: string | null, itemById: ReadonlyMap<string, Item>): Item[]
```

The item and all that hold it, the outermost first; empty for an unknown id.

**`withLinkedPlans`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:94-100` · function · ×1 files · ×1 uses

```ts
export function withLinkedPlans(work: WorkGraph, planId: string): string[]
```

The plan and those it or its parts are linked to directly, in either direction.
