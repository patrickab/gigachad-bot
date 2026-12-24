# `src/frontend/features/pi/planGraph/PlanGraphCard.tsx`

A card of the plan graph as a React Flow node: one look for plans, waves and tasks, closed as a box, open as the header…

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CardActions`](#interface-CardActions) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:19-24` |
| [`CardActionsContext`](#interface-CardActionsContext) | constant | ×1 | ×2 | What a card's buttons do, provided by the surface. | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:27` |
| [`PlanGraphCard`](#interface-PlanGraphCard) | constant | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:45-85` |
| [`PlanGraphCardNode`](#interface-PlanGraphCardNode) | type | ×1 | ×3 | `isDimmed`: another card is selected and this one is not in its chain. | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:17` |

<a id="interface-CardActions"></a>

**`CardActions`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:19-24` · interface · ×1 files · ×1 uses

```tsx
export interface CardActions
```

<a id="interface-CardActionsContext"></a>

**`CardActionsContext`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:27` · constant · ×1 files · ×2 uses

```tsx
export const CardActionsContext
```

What a card's buttons do, provided by the surface.

<a id="interface-PlanGraphCard"></a>

**`PlanGraphCard`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:45-85` · constant · ×1 files · ×1 uses

```tsx
export const PlanGraphCard
```

<a id="interface-PlanGraphCardNode"></a>

**`PlanGraphCardNode`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:17` · type · ×1 files · ×3 uses

```tsx
export type PlanGraphCardNode
```

`isDimmed`: another card is selected and this one is not in its chain.
