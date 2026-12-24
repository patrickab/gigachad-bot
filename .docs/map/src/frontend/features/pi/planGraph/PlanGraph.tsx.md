# `src/frontend/features/pi/planGraph/PlanGraph.tsx`

The plan graph of the factory panel: the drawing surface and the details strip of the selected card, beside it or below…

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/lib/domain/workGraph.ts`](../../../lib/domain/workGraph.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/LazyPlanGraph.ts`](LazyPlanGraph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraph`](#interface-PlanGraph) | function | ×0 | ×0 | The plans of `shownPlanIds` with their waves and tasks. | `src/frontend/features/pi/planGraph/PlanGraph.tsx:25-77` |

<a id="interface-PlanGraph"></a>

**`PlanGraph`** · `src/frontend/features/pi/planGraph/PlanGraph.tsx:25-77` · function · ×0 files · ×0 uses

```tsx
export function PlanGraph({ work, shownPlanIds, changePlan, detailsOpenerOf }: PlanGraphProps): ReactElement
```

The plans of `shownPlanIds` with their waves and tasks.
