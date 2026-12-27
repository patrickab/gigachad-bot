# `src/frontend/features/factory/panel/decisionsByNodeId.ts`

The owner's open decisions by the node of the plan graph they belong to, for the overview (./FactorySidebar) and a…

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDecisionsByNodeId`](#interface-useDecisionsByNodeId) | function | ×2 | ×2 | The inbox's `decisions` by their node of `work`; the same map until its content changes, as the graph computes all… | `src/frontend/features/factory/panel/decisionsByNodeId.ts:10-17` |

<a id="interface-useDecisionsByNodeId"></a>

**`useDecisionsByNodeId`** · `src/frontend/features/factory/panel/decisionsByNodeId.ts:10-17` · function · ×2 files · ×2 uses

```ts
export function useDecisionsByNodeId(
  decisions: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph | undefined,
): ReadonlyMap<string, readonly DecisionItem[]>
```

The inbox's `decisions` by their node of `work`; the same map until its content changes, as the graph computes all facts anew for another.
