# `src/frontend/features/editor/architecture/useCardFit.ts`

Grows an architecture card to the text its user types and sets how small it can be resized.

Diagrams must open exactly as saved, so this measures what the text needs but changes a card only after an edit or a resize.

Consumes:
- The count of the user's text edits from the card's text editor
- The stylesheet rule for `data-measuring`, which lays the text out uncut while it is measured

Provides:
- Growth of the card in width and height, saved as a size change, after the user edited its text
- The minimum height for resizing, and the height a resized card needs for its text

Invariants:
- Opening, selecting or measuring a card never reports a change
- A card only grows by itself and never shrinks
- The resize floor is never above the card's own height: React Flow would shrink a card that starts below it

Facts:
- Measuring waits for the next frame, so a burst of keystrokes forces one layout
- The width grows only until no word breaks; everything else wraps
- Each growth while typing is one write to the server for an element that is already saved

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
