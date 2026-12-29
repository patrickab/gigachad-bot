# `src/frontend/features/factory/panel/usePlanPages.ts`

What the pages of the factory (./FactoryItemPage, ./FactoryGraphPage) read of a repository's brainstorm: its cards, the…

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
- [`src/frontend/hooks/useOpenAsks.ts`](../../../hooks/useOpenAsks.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PLAN_SCOPES`](#interface-PLAN_SCOPES) | constant | ×2 | ×2 | The options of whose plans show. | `src/frontend/features/factory/panel/usePlanPages.ts:17` |
| [`coderHandle`](#interface-coderHandle) | function | ×2 | ×3 | The agent page of a task that was started, null for every other node. | `src/frontend/features/factory/panel/usePlanPages.ts:46-49` |
| [`usePlanPages`](#interface-usePlanPages) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/usePlanPages.ts:23-43` |

<a id="interface-PLAN_SCOPES"></a>

**`PLAN_SCOPES`** · `src/frontend/features/factory/panel/usePlanPages.ts:17` · constant · ×2 files · ×2 uses

```ts
export const PLAN_SCOPES
```

The options of whose plans show.

<a id="interface-coderHandle"></a>

**`coderHandle`** · `src/frontend/features/factory/panel/usePlanPages.ts:46-49` · function · ×2 files · ×3 uses

```ts
export function coderHandle(answer: Brainstorm | null, nodeId: string): string | null
```

The agent page of a task that was started, null for every other node.

<a id="interface-usePlanPages"></a>

**`usePlanPages`** · `src/frontend/features/factory/panel/usePlanPages.ts:23-43` · function · ×2 files · ×2 uses

```ts
export function usePlanPages(brainstormRef: BrainstormRef, origin: string | null, isShown: boolean)
```
