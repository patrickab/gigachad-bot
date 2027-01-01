# `src/frontend/features/factory/panel/usePlanPages.ts`

Reads a repository's brainstorm for the factory's plan pages: cards, plan graph inputs and open decisions

Consumes:
- The brainstorm read, only while the page is shown
- The overview, decision and plan graph models that derive from it

Provides:
- Cards, sections, the work graph, facts per node and the loader for settled plans
- The coder agent handle of a started task
- The Local and Global plan scope options

Invariants:
- Work graph, graph nodes and settled plans keep their identity until their content changes, as the plan graph lays out anew for each new object

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](useBrainstorm.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](../../pi/factory/FactoryPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryViewOf`](#interface-FactoryViewOf) | type | ×3 | ×3 | What the factory view was opened for: its plans show in full at first, a session's own ones alone. | `src/frontend/features/factory/panel/usePlanPages.ts:22` |
| [`usePlanPages`](#interface-usePlanPages) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/usePlanPages.ts:42-61` |
| [`usePlanScope`](#interface-usePlanScope) | constant | ×2 | ×2 |  | `src/frontend/features/factory/panel/usePlanPages.ts:27` |
| [`PLAN_SCOPES`](#interface-PLAN_SCOPES) | constant | ×1 | ×1 | The options of whose plans show. | `src/frontend/features/factory/panel/usePlanPages.ts:18` |
| [`PlanPages`](#interface-PlanPages) | type | ×1 | ×1 |  | `src/frontend/features/factory/panel/usePlanPages.ts:40` |
| [`switchPlanScope`](#interface-switchPlanScope) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/usePlanPages.ts:25` |
| [`useOwnPlansFirst`](#interface-useOwnPlansFirst) | function | ×1 | ×1 | Ends what was switched to with each look at a session's view, so that it always opens on that session's own plans. | `src/frontend/features/factory/panel/usePlanPages.ts:30-34` |
| [`PlanScope`](#interface-PlanScope) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/usePlanPages.ts:19` |

<a id="interface-FactoryViewOf"></a>

**`FactoryViewOf`** · `src/frontend/features/factory/panel/usePlanPages.ts:22` · type · ×3 files · ×3 uses

```ts
export type FactoryViewOf
```

What the factory view was opened for: its plans show in full at first, a session's own ones alone.

<a id="interface-usePlanPages"></a>

**`usePlanPages`** · `src/frontend/features/factory/panel/usePlanPages.ts:42-61` · function · ×3 files · ×3 uses

```ts
export function usePlanPages(brainstormRef: BrainstormRef | null, origin: string | null, isShown: boolean)
```

<a id="interface-usePlanScope"></a>

**`usePlanScope`** · `src/frontend/features/factory/panel/usePlanPages.ts:27` · constant · ×2 files · ×2 uses

```ts
export const usePlanScope
```

<a id="interface-PLAN_SCOPES"></a>

**`PLAN_SCOPES`** · `src/frontend/features/factory/panel/usePlanPages.ts:18` · constant · ×1 files · ×1 uses

```ts
export const PLAN_SCOPES
```

The options of whose plans show.

<a id="interface-PlanPages"></a>

**`PlanPages`** · `src/frontend/features/factory/panel/usePlanPages.ts:40` · type · ×1 files · ×1 uses

```ts
export type PlanPages
```

<a id="interface-switchPlanScope"></a>

**`switchPlanScope`** · `src/frontend/features/factory/panel/usePlanPages.ts:25` · constant · ×1 files · ×1 uses

```ts
export const switchPlanScope
```

<a id="interface-useOwnPlansFirst"></a>

**`useOwnPlansFirst`** · `src/frontend/features/factory/panel/usePlanPages.ts:30-34` · function · ×1 files · ×1 uses

```ts
export function useOwnPlansFirst(viewOf: FactoryViewOf, isShown: boolean)
```

Ends what was switched to with each look at a session's view, so that it always opens on that session's own plans.

<a id="interface-PlanScope"></a>

**`PlanScope`** · `src/frontend/features/factory/panel/usePlanPages.ts:19` · type · ×0 files · ×0 uses

```ts
export type PlanScope
```
