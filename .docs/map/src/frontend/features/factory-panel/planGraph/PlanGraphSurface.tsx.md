# `src/frontend/features/factory-panel/planGraph/PlanGraphSurface.tsx`

The plan graph on the shared diagram surface: plans from left to right, each opening in place into its waves and tasks,…

## Directory

- [`src/frontend/features/factory-panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/diagram/DiagramLine.tsx`](../../../components/diagram/DiagramLine.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../../../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/features/factory-panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory-panel/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/factory-panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraphSurface`](#interface-PlanGraphSurface) | function | ×1 | ×1 | The plans of `shownPlanIds` as a graph; fills its parent's box. | `src/frontend/features/factory-panel/planGraph/PlanGraphSurface.tsx:64-151` |

<a id="interface-PlanGraphSurface"></a>

**`PlanGraphSurface`** · `src/frontend/features/factory-panel/planGraph/PlanGraphSurface.tsx:64-151` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphSurface({ work, shownPlanIds, factsById, nowMs, selectedId, onSelect }: PlanGraphSurfaceProps): ReactElement
```

The plans of `shownPlanIds` as a graph; fills its parent's box.
