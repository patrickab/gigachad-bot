# `src/frontend/features/factory/panel/planGraph/StateDot.tsx`

The coloured state mark of the plan graph, with a distinct shape or sign per state

Consumes:
- The plan graph model's state tones and the shared status dot

Provides:
- One mark per tone, readable without colour
- The set of tones that mean work is under way

Facts:
- A share of work done is drawn only for running, review and merging tones and when it is above zero
- The `owner` tone is an exclamation mark drawn here, not a status dot

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/ui/SessionDot.tsx`](../../../../components/ui/SessionDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](../DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](../FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/NodeDetails.tsx`](../NodeDetails.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateDot`](#interface-StateDot) | function | ×8 | ×13 | `label` says the state where no text beside the dot does. | `src/frontend/features/factory/panel/planGraph/StateDot.tsx:18-23` |

<a id="interface-StateDot"></a>

**`StateDot`** · `src/frontend/features/factory/panel/planGraph/StateDot.tsx:18-23` · function · ×8 files · ×13 uses

```tsx
export function StateDot({ tone, label, className }: { tone: StateTone; label?: string; className?: string })
```

`label` says the state where no text beside the dot does.
