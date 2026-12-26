# `src/frontend/features/factory-panel/planGraph/PlanGraph.tsx`

The plan graph of the factory panel: the drawing surface with the details of the selected card in the shared details…

## Directory

- [`src/frontend/features/factory-panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/diagram/DiagramDetails.tsx`](../../../components/diagram/DiagramDetails.tsx.md)
- [`src/frontend/features/factory-panel/decideInbox.ts`](../decideInbox.ts.md)
- [`src/frontend/features/factory-panel/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/planGraph/LazyPlanGraph.ts`](LazyPlanGraph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraph`](#interface-PlanGraph) | function | ×0 | ×0 | The plans of `shownPlanIds` with their waves and tasks. | `src/frontend/features/factory-panel/planGraph/PlanGraph.tsx:39-75` |

<a id="interface-PlanGraph"></a>

**`PlanGraph`** · `src/frontend/features/factory-panel/planGraph/PlanGraph.tsx:39-75` · function · ×0 files · ×0 uses

```tsx
export function PlanGraph({
  work, graphNodes, shownPlanIds, decisionsByNodeId, renderDecisions, changePlan, detailsOpenerOf,
}: PlanGraphProps): ReactElement
```

The plans of `shownPlanIds` with their waves and tasks.
