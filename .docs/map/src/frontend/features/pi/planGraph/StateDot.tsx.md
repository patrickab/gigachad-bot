# `src/frontend/features/pi/planGraph/StateDot.tsx`

The coloured dot for the state of a plan, wave or task, shared by the plan graph's cards and details strip.

Consumes:
- The state tones of the plan graph's model

Provides:
- One colour per state tone, the same in the card and the strip

Facts:
- The dot is hidden from screen readers, so the state's words must stand beside it

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateDot`](#interface-StateDot) | function | ×3 | ×3 |  | `src/frontend/features/pi/planGraph/StateDot.tsx:13-15` |

<a id="interface-StateDot"></a>

**`StateDot`** · `src/frontend/features/pi/planGraph/StateDot.tsx:13-15` · function · ×3 files · ×3 uses

```tsx
export function StateDot({ tone }: { tone: StateTone })
```
