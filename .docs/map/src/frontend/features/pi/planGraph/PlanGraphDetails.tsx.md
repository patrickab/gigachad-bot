# `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`

The strip of the plan graph's selected card: what the card may shorten in full, its links in both directions, and for a…

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../../components/ui/PillPopover.tsx.md)
- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/domain/workGraph.ts`](../../../lib/domain/workGraph.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/FactorySidebar.tsx`](../FactorySidebar.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanChanges`](#interface-PlanChanges) | interface | ×2 | ×3 |  | `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:24` |
| [`PlanGraphDetails`](#interface-PlanGraphDetails) | function | ×1 | ×1 | The selected node's strip. | `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:46-132` |

<a id="interface-PlanChanges"></a>

**`PlanChanges`** · `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:24` · interface · ×2 files · ×3 uses

```tsx
export interface PlanChanges
```

<a id="interface-PlanGraphDetails"></a>

**`PlanGraphDetails`** · `src/frontend/features/pi/planGraph/PlanGraphDetails.tsx:46-132` · function · ×1 files · ×1 uses

```tsx
export function PlanGraphDetails({ work, node, onSelect, onClose, changePlan, openDetails }: PlanGraphDetailsProps): ReactElement
```

The selected node's strip.
