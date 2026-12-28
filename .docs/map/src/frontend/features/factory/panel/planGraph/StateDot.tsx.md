# `src/frontend/features/factory/panel/planGraph/StateDot.tsx`

The shared state dot in the plan graph's tones, for the card, the toolbar and the details, so that a state has one look.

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
| [`StateDot`](#interface-StateDot) | function | ×3 | ×8 | `share`: how much of the work is done, 0 to 1; shown only while it is on its way. | `src/frontend/features/factory/panel/planGraph/StateDot.tsx:26-40` |
| [`AT_WORK_TONES`](#interface-AT_WORK_TONES) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/StateDot.tsx:23` |

<a id="interface-StateDot"></a>

**`StateDot`** · `src/frontend/features/factory/panel/planGraph/StateDot.tsx:26-40` · function · ×3 files · ×8 uses

```tsx
export function StateDot({ tone, share, className }: { tone: StateTone; share?: number | null; className?: string })
```

`share`: how much of the work is done, 0 to 1; shown only while it is on its way.

<a id="interface-AT_WORK_TONES"></a>

**`AT_WORK_TONES`** · `src/frontend/features/factory/panel/planGraph/StateDot.tsx:23` · constant · ×1 files · ×1 uses

```tsx
export const AT_WORK_TONES: ReadonlySet<StateTone>
```
