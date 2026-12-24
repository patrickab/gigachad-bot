# `src/frontend/features/editor/architecture/useCardFit.ts`

Keeps an architecture card large enough for its text and sets the smallest size it can be resized to.

Consumes:
- The card's text drafts and rendered size, measured in the page

Provides:
- Growth of the card, saved as a size change, while the user types
- The minimum width and height for resizing, and the autosized height of the bullet fields

Invariants:
- A card only grows by itself and never shrinks, so a size the user chose stays until the text needs more
- While a resize is running, overflow of the text does not change the card, so the drag is not fought

Facts:
- Content height is added up from the rows, because the body stretches to fill the card and its own height says nothing
- Measuring the content's height and overflow waits for the next frame, to avoid a forced layout on every keystroke; the width of a new title is measured at once, during render
- A word too long to wrap widens the card

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/architectureLabelWidth.ts`](architectureLabelWidth.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCardFit`](#interface-useCardFit) | function | ×1 | ×1 | Auto-fit: the content's natural size is a floor for the card. The card grows when text stops fitting (vertically or… | `src/frontend/features/editor/architecture/useCardFit.ts:12-60` |

<a id="interface-useCardFit"></a>

**`useCardFit`** · `src/frontend/features/editor/architecture/useCardFit.ts:12-60` · function · ×1 files · ×1 uses

```ts
export function useCardFit(data: ArchitectureNodeData, { titleDraft, bulletDrafts, editingTitle, bulletRefs, cardSize }: {
  titleDraft: string
  bulletDrafts: readonly string[]
  editingTitle: boolean
  bulletRefs: RefObject<Array<HTMLTextAreaElement | null>>
  cardSize: { width: number, height: number }
})
```

Auto-fit: the content's natural size is a floor for the card. The card
grows when text stops fitting (vertically or horizontally) and never
shrinks on its own, so a size the user chose sticks until the text needs more.
Also autosizes the bullet textareas. `fitHeight` and `minNodeWidth` are the resize floors;
while `resizingRef` is set the card only measures, so a resize drag is not fought.
