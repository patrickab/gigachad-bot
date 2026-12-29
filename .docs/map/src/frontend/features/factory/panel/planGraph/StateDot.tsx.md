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

- [`src/frontend/components/ui/StatusDot.tsx`](../../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateDot`](#interface-StateDot) | function | ×3 | ×8 | `share`: how much of the work is done, 0 to 1; shown only while it is on its way. | `src/frontend/features/factory/panel/planGraph/StateDot.tsx:22-36` |
| [`AT_WORK_TONES`](#interface-AT_WORK_TONES) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/StateDot.tsx:19` |

<a id="interface-StateDot"></a>

**`StateDot`** · `src/frontend/features/factory/panel/planGraph/StateDot.tsx:22-36` · function · ×3 files · ×8 uses

```tsx
export function StateDot({ tone, share, className }: { tone: StateTone; share?: number | null; className?: string })
```

`share`: how much of the work is done, 0 to 1; shown only while it is on its way.

<a id="interface-AT_WORK_TONES"></a>

**`AT_WORK_TONES`** · `src/frontend/features/factory/panel/planGraph/StateDot.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const AT_WORK_TONES: ReadonlySet<StateTone>
```
