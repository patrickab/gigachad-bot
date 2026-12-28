# `src/frontend/features/factory/panel/UnloadedPlan.tsx`

Loads an ended plan once a view opens it, and shows the loading state or the failure in its place

Consumes:
- The brainstorm's `loadPlan`, which rejects with the read's failure

Provides:
- A component and a hook that load the named plans and report failures with a retry

Invariants:
- Whatever opens an ended plan must mount `UnloadedPlan` or name it to `usePlanLoads`: the load failure shows only there

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UnloadedPlan`](#interface-UnloadedPlan) | function | ×3 | ×4 | Loads the ended plan `planId` and stands for what hangs under it until that is there. | `src/frontend/features/factory/panel/UnloadedPlan.tsx:48-61` |
| [`UnloadedPlans`](#interface-UnloadedPlans) | interface | ×3 | ×3 | The ended plans that are not loaded, by id, and what loads one. | `src/frontend/features/factory/panel/UnloadedPlan.tsx:16-19` |
| [`usePlanLoads`](#interface-usePlanLoads) | function | ×1 | ×1 | Loads the ended plans `planIds`; `failures` tells by plan id why a load failed, until `retry` or another set of ids. | `src/frontend/features/factory/panel/UnloadedPlan.tsx:24-45` |

<a id="interface-UnloadedPlan"></a>

**`UnloadedPlan`** · `src/frontend/features/factory/panel/UnloadedPlan.tsx:48-61` · function · ×3 files · ×4 uses

```tsx
export function UnloadedPlan({ planId, loadPlan, className }: { planId: string; loadPlan: LoadPlan; className?: string })
```

Loads the ended plan `planId` and stands for what hangs under it until that is there.

<a id="interface-UnloadedPlans"></a>

**`UnloadedPlans`** · `src/frontend/features/factory/panel/UnloadedPlan.tsx:16-19` · interface · ×3 files · ×3 uses

```tsx
export interface UnloadedPlans
```

The ended plans that are not loaded, by id, and what loads one.

<a id="interface-usePlanLoads"></a>

**`usePlanLoads`** · `src/frontend/features/factory/panel/UnloadedPlan.tsx:24-45` · function · ×1 files · ×1 uses

```tsx
export function usePlanLoads(planIds: readonly string[], loadPlan: LoadPlan)
```

Loads the ended plans `planIds`; `failures` tells by plan id why a load failed, until `retry` or another set of ids.
