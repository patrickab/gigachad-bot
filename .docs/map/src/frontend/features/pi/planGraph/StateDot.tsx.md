# `src/frontend/features/pi/planGraph/StateDot.tsx`

The state sign of a plan, wave or task in the plan graph, shared by cards, toolbar and details.

A thin mapping of the plan graph's state tones to the app's shared status dot.

Consumes:
- The state tones of the plan graph's model
- The shared status dot with its icon and size options

Provides:
- One colour and one sign or shape per state tone, so that states are told apart without colour

Facts:
- The dot is hidden from screen readers, so the state's words must stand beside it
- The ring of a waiting node follows the diagram's stroke scale, else it vanishes zoomed out
- The colours of building, review and merging are the theme's green with another hue, as the palette has no token for them

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateDot`](#interface-StateDot) | function | ×3 | ×8 |  | `src/frontend/features/pi/planGraph/StateDot.tsx:22-25` |

<a id="interface-StateDot"></a>

**`StateDot`** · `src/frontend/features/pi/planGraph/StateDot.tsx:22-25` · function · ×3 files · ×8 uses

```tsx
export function StateDot({ tone, className }: { tone: StateTone; className?: string })
```
