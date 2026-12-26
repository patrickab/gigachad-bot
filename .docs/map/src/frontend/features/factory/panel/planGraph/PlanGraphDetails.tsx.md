# `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`

What the details panel of the plan graph says about the selected card, and what the owner can do there: everything the…

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/factory/panel/AgentLine.tsx`](../AgentLine.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../agentWindow.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../decideInbox.ts.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanChanges`](#interface-PlanChanges) | interface | ×2 | ×3 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:35` |
| [`KIND_LABELS`](#interface-KIND_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:49` |
| [`PlanActions`](#interface-PlanActions) | function | ×1 | ×1 | What can be done with the selected node as a whole; its links are changed where they are listed. | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:75-84` |
| [`PlanChangeState`](#interface-PlanChangeState) | interface | ×1 | ×3 | Where the changes of one plan stand. | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:41-47` |
| [`PlanGraphDetails`](#interface-PlanGraphDetails) | function | ×1 | ×1 | The selected node's details, most pressing first. | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:127-166` |
| [`NewLinkDraft`](#interface-NewLinkDraft) | interface | ×0 | ×0 | A plan picked to be linked, not sent yet. | `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:38` |

<a id="interface-PlanChanges"></a>

**`PlanChanges`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:35` · interface · ×2 files · ×3 uses

```tsx
export interface PlanChanges
```

<a id="interface-KIND_LABELS"></a>

**`KIND_LABELS`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:49` · constant · ×1 files · ×1 uses

```tsx
export const KIND_LABELS: Record<WorkKind, string>
```

<a id="interface-PlanActions"></a>

**`PlanActions`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:75-84` · function · ×1 files · ×1 uses

```tsx
export function PlanActions({ node, isChanging, onChange, openDetails }: PlanActionsProps): ReactElement
```

What can be done with the selected node as a whole; its links are changed where they are listed.

<a id="interface-PlanChangeState"></a>

**`PlanChangeState`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:41-47` · interface · ×1 files · ×3 uses

```tsx
export interface PlanChangeState
```

Where the changes of one plan stand.

<a id="interface-PlanGraphDetails"></a>

**`PlanGraphDetails`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:127-166` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({
  work, node, factsById, nowMs, onSelect, renderDecisions, changeState, change, onNewLinkChange, ref,
}: PlanGraphDetailsProps): ReactElement
```

The selected node's details, most pressing first.

<a id="interface-NewLinkDraft"></a>

**`NewLinkDraft`** · `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx:38` · interface · ×0 files · ×0 uses

```tsx
export interface NewLinkDraft
```

A plan picked to be linked, not sent yet.
