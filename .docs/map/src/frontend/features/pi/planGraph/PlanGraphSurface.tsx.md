# `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`

The plan graph's drawing surface: plans from left to right, each opening in place into its waves and tasks, on a…

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](../../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphConnection.tsx`](PlanGraphConnection.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/domain/workGraph.ts`](../../../lib/domain/workGraph.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraphSurface`](#interface-PlanGraphSurface) | function | ×1 | ×1 | The plans of `shownPlanIds` as a graph; fills its parent's box. | `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx:49-114` |

<a id="interface-PlanGraphSurface"></a>

**`PlanGraphSurface`** · `src/frontend/features/pi/planGraph/PlanGraphSurface.tsx:49-114` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphSurface({ work, shownPlanIds, selectedId, onSelect }: PlanGraphSurfaceProps): ReactElement
```

The plans of `shownPlanIds` as a graph; fills its parent's box.
