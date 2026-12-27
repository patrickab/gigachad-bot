# `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`

What the plan graph knows of a node, on the page of its card (../FactoryItemPage): everything the card leaves out in…

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/AgentLine.tsx`](../AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../agentWindow.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../decideInbox.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../FactoryItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KIND_LABELS`](#interface-KIND_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:27` |
| [`PlanGraphDetails`](#interface-PlanGraphDetails) | function | ×1 | ×1 | The node's details, most pressing first. | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:56-93` |

<a id="interface-KIND_LABELS"></a>

**`KIND_LABELS`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:27` · constant · ×1 files · ×1 uses

```tsx
export const KIND_LABELS: Record<WorkKind, string>
```

<a id="interface-PlanGraphDetails"></a>

**`PlanGraphDetails`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:56-93` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({
  work, node, factsById, nowMs, onSelect, renderDecisions, hasTitle = true, unloadedPart = null,
}: PlanGraphDetailsProps): ReactElement
```

The node's details, most pressing first.
