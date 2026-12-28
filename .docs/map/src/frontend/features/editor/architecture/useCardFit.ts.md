# `src/frontend/features/editor/architecture/useCardFit.ts`

Grows an architecture card to the text its user types and sets how small it can be resized.

Diagrams must open exactly as saved, so this measures what the text needs but changes a card only after an edit or a resize. While the user types, only the diagram on the screen grows; the size is saved together with the text.

Consumes:
- The count of the user's unsaved text edits from the card's text editor
- The stylesheet rule for `data-measuring`, which lays the text out uncut while it is measured
- React Flow's node changes, through which the local copy of the node is resized as by its own resizer

Provides:
- Growth of the card on the screen while its text is typed, which its connections follow
- The size to save with an edited text, and a way back to the saved size when nothing is saved
- The minimum height for resizing, and the height a resized card needs for its text

Invariants:
- This file never writes to the model: the card saves the size
- A card is never shown or saved smaller than its saved size because of its text
- The resize floor is never above the card's own height: React Flow would shrink a card that starts below it

State:
- Whether the card is currently shown larger than saved, per card

Facts:
- Measuring waits for the next frame, so a burst of keystrokes forces one layout
- The width grows only until no word breaks; everything else wraps
- New node data rebuilds the nodes at their saved size, so the growth is applied again when the data changes during an edit
- A frame around a growing card grows only once the edit is saved, since frames are computed from the graph

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CARD_BORDERS_PX`](#interface-CARD_BORDERS_PX) | constant | ×1 | ×1 | Both borders of a card on one axis. | `src/frontend/features/editor/architecture/useCardFit.ts:10` |
| [`useCardFit`](#interface-useCardFit) | function | ×1 | ×1 | Shows the card at the size its text needs, never below its saved one, while `textEditCount` says there are unsaved… | `src/frontend/features/editor/architecture/useCardFit.ts:34-79` |

<a id="interface-CARD_BORDERS_PX"></a>

**`CARD_BORDERS_PX`** · `src/frontend/features/editor/architecture/useCardFit.ts:10` · constant · ×1 files · ×1 uses

```ts
export const CARD_BORDERS_PX
```

Both borders of a card on one axis.

<a id="interface-useCardFit"></a>

**`useCardFit`** · `src/frontend/features/editor/architecture/useCardFit.ts:34-79` · function · ×1 files · ×1 uses

```ts
export function useCardFit(data: ArchitectureNodeData, { textRef, textEditCount, titleDraft, bulletDrafts, cardSize, selected }: {
  textRef: RefObject<HTMLElement | null>
  textEditCount: number
  titleDraft: string
  bulletDrafts: readonly string[]
  cardSize: CardSize
  selected: boolean
})
```

Shows the card at the size its text needs, never below its saved one, while `textEditCount` says there are unsaved edits.
`sizeForText` answers the size to save with the text, `minHeight` how low a resize may go, `discardGrowth` shows the saved size again.
