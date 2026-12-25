# `src/frontend/features/pi/planGraph/PlanGraphCard.tsx`

Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures.

Plans, waves and tasks share one look. A closed card is a box; an open one becomes the header of a frame around its contents. Zoomed out it shows less in larger type, so that the whole graph reads as a map of the work.

Consumes:
- All it shows from its node's `data`, and what its buttons do through a context the surface provides
- The fixed card sizes of the layout; words and tones from the graph's model
- The level of detail of the surrounding shared diagram surface

Provides:
- A React Flow node with one button to select the card and, when it has contents, one to open or close it

Invariants:
- It renders again only for a new `data` object or another level of detail: anything new it shows has to come in through `data`
- The size comes from the layout, never from the content: every text is cut to the lines that fit
- Only the two buttons take the pointer, so a press on an open frame's body reaches the surface and clears the selection
- Where the state is shown as a sign alone, hidden text gives state and issue in words, so that the select button's accessible name tells them

Facts:
- The header is passed as content and not through the shared card's `header`: that would remount the open button on opening, which then loses the focus
- The invisible connection handles are needed: React Flow draws no edge without them
- The line on what goes on gets a second line through a container query on the height a one-line title leaves free, so its box must keep a definite height
- An issue below the card takes the border and a sign of its own; the state keeps its place
- At the smallest level of detail the open control is left out, as it would be a target of a few pixels
- At the smallest level of detail a closed card that is blocked or needs the owner is tinted, as its sign shrinks to a few pixels near the smallest zoom; an open one shows it by border and sign only
- A card reports being reached only for a visible keyboard focus, not for a mouse press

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
