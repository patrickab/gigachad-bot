# `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts`

Loads the factory panel's plan graph only when it is first shown, and only in the browser.

Drawing the graph needs large diagram libraries (React Flow and libavoid). Loading it separately keeps them out of the factory panel's own bundle.

Consumes:
- The plan graph component, through a dynamic import

Provides:
- The plan graph with the same props, not rendered on the server

Invariants:
- The factory panel must import the graph through this file: a static import would pull the diagram libraries into its bundle

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../FactoryItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyPlanGraph`](#interface-LazyPlanGraph) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:7-10` |

<a id="interface-LazyPlanGraph"></a>

**`LazyPlanGraph`** · `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:7-10` · constant · ×2 files · ×2 uses

```ts
export const LazyPlanGraph
```
