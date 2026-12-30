# `src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`

The graph of plans, waves and tasks as one component that fills its parent's box and reports the pressed card.

Consumes:
- The work graph, facts per node, the ids of the plans to show and the selected id
- The loader of ended plans that are not loaded, or null

Provides:
- The drawing with a hint when no plan is to be shown; the caller opens the pressed node
- A focus plan for a graph about one plan, which starts with its waves in sight

Invariants:
- The set of shown plan ids must stay the same object while its content does: a new one lays the graph out again

Facts:
- It needs a parent with a height
- The clock ticks every 30 s only while a node is running

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](../UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../../../hooks/useNowMs.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts`](LazyPlanGraph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanGraph`](#interface-PlanGraph) | function | ×0 | ×0 | Fills its parent's box. | `src/frontend/features/factory/panel/planGraph/PlanGraph.tsx:30-55` |

<a id="interface-PlanGraph"></a>

**`PlanGraph`** · `src/frontend/features/factory/panel/planGraph/PlanGraph.tsx:30-55` · function · ×0 files · ×0 uses

```tsx
export function PlanGraph({
  work, factsById, shownPlanIds, selectedId, onOpen, onClear, unloadedPlans = null, focusPlanId,
}: PlanGraphProps): ReactElement
```

Fills its parent's box.
