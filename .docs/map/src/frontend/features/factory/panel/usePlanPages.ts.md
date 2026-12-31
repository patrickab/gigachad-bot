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
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../pi/session-page/SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePlanPages`](#interface-usePlanPages) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/usePlanPages.ts:23-42` |
| [`PLAN_SCOPES`](#interface-PLAN_SCOPES) | constant | ×2 | ×2 | The options of whose plans show. | `src/frontend/features/factory/panel/usePlanPages.ts:16` |
| [`PlanScope`](#interface-PlanScope) | type | ×1 | ×3 |  | `src/frontend/features/factory/panel/usePlanPages.ts:17` |
| [`coderHandle`](#interface-coderHandle) | function | ×1 | ×1 | The agent page of a task that was started, null for every other node. | `src/frontend/features/factory/panel/usePlanPages.ts:45-48` |

<a id="interface-usePlanPages"></a>

**`usePlanPages`** · `src/frontend/features/factory/panel/usePlanPages.ts:23-42` · function · ×3 files · ×3 uses

```ts
export function usePlanPages(brainstormRef: BrainstormRef | null, origin: string | null, isShown: boolean)
```

<a id="interface-PLAN_SCOPES"></a>

**`PLAN_SCOPES`** · `src/frontend/features/factory/panel/usePlanPages.ts:16` · constant · ×2 files · ×2 uses

```ts
export const PLAN_SCOPES
```

The options of whose plans show.

<a id="interface-PlanScope"></a>

**`PlanScope`** · `src/frontend/features/factory/panel/usePlanPages.ts:17` · type · ×1 files · ×3 uses

```ts
export type PlanScope
```

<a id="interface-coderHandle"></a>

**`coderHandle`** · `src/frontend/features/factory/panel/usePlanPages.ts:45-48` · function · ×1 files · ×1 uses

```ts
export function coderHandle(answer: Brainstorm | null, nodeId: string): string | null
```

The agent page of a task that was started, null for every other node.
