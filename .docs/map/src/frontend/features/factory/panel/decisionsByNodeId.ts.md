# `src/frontend/features/factory/panel/decisionsByNodeId.ts`

The owner's open decisions by the node of the plan graph they belong to.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/diagram/useUnchangedItems.ts`](../../../components/diagram/useUnchangedItems.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDecisionsByNodeId`](#interface-useDecisionsByNodeId) | function | ×1 | ×1 | `decisions` by their node of `work`; the same map until its content changes, as the graph lays out anew for another. | `src/frontend/features/factory/panel/decisionsByNodeId.ts:11-17` |

<a id="interface-useDecisionsByNodeId"></a>

**`useDecisionsByNodeId`** · `src/frontend/features/factory/panel/decisionsByNodeId.ts:11-17` · function · ×1 files · ×1 uses

```ts
export function useDecisionsByNodeId(
  decisions: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph | undefined,
): ReadonlyMap<string, readonly DecisionItem[]>
```

`decisions` by their node of `work`; the same map until its content changes, as the graph lays out anew for another.
