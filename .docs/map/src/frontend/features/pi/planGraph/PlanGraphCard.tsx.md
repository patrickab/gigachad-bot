# `src/frontend/features/pi/planGraph/PlanGraphCard.tsx`

Draws one card of the plan graph: a plan, wave or task with its title, state and progress.

Plans, waves and tasks share one look. A closed card is a box; an open one becomes the header of a frame around its contents. The frame itself, with selection and emphasis, is the one every diagram of the app uses.

Consumes:
- All it shows from its node's `data`, and what its buttons do through a context the surface provides
- The fixed card sizes of the layout and the state words and tones of the graph's model

Provides:
- A React Flow node with one button to select the card and, when it has contents, one to open or close it

Invariants:
- It renders again only for a new `data` object: anything new it shows has to come in there
- The size comes from the layout, never from the content: the title is cut to the lines that fit
- Only the two buttons take the pointer, so a press on an open frame's body reaches the surface and clears the selection

Facts:
- The header is passed as content and not through the shared card's `header`: that would remount the open button on opening, which then loses the focus
- The invisible connection handles are needed: React Flow draws no edge without them
- A card reports being reached only for a visible keyboard focus, not for a mouse press
- The open control sits at the left edge, the spot that stays in place when the card grows into a frame

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/pi/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraphModel.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CardActions`](#interface-CardActions) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:21-26` |
| [`CardActionsContext`](#interface-CardActionsContext) | constant | ×1 | ×2 | What a card's buttons do, provided by the surface. | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:29` |
| [`CardFactsContext`](#interface-CardFactsContext) | constant | ×1 | ×2 | The figures the cards show beside `work`; apart from the node data, so that the clock does not lay the graph out again. | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:32-34` |
| [`PlanGraphCard`](#interface-PlanGraphCard) | constant | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:52-104` |
| [`PlanGraphCardNode`](#interface-PlanGraphCardNode) | type | ×1 | ×3 | `isDimmed`: another card is selected and this one is not in its chain. | `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:19` |

<a id="interface-CardActions"></a>

**`CardActions`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:21-26` · interface · ×1 files · ×1 uses

```tsx
export interface CardActions
```

<a id="interface-CardActionsContext"></a>

**`CardActionsContext`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:29` · constant · ×1 files · ×2 uses

```tsx
export const CardActionsContext
```

What a card's buttons do, provided by the surface.

<a id="interface-CardFactsContext"></a>

**`CardFactsContext`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:32-34` · constant · ×1 files · ×2 uses

```tsx
export const CardFactsContext
```

The figures the cards show beside `work`; apart from the node data, so that the clock does not lay the graph out again.

<a id="interface-PlanGraphCard"></a>

**`PlanGraphCard`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:52-104` · constant · ×1 files · ×1 uses

```tsx
export const PlanGraphCard
```

<a id="interface-PlanGraphCardNode"></a>

**`PlanGraphCardNode`** · `src/frontend/features/pi/planGraph/PlanGraphCard.tsx:19` · type · ×1 files · ×3 uses

```tsx
export type PlanGraphCardNode
```

`isDimmed`: another card is selected and this one is not in its chain.
