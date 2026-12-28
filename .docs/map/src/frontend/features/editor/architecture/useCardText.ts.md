# `src/frontend/features/editor/architecture/useCardText.ts`

Text editing inside an architecture card: title and bullet drafts, caret moves and the text to save on leaving.

Consumes:
- The card's title and bullets from the model
- The surface's one-time claim that opens a freshly created card in title editing
- Whether React Flow has measured the card

Provides:
- The cleaned title and bullets when the card ends the edit, or null when they equal the model's; the card writes them
- A count of the user's unsaved text edits, which lets the card grow; a model update, a click below the bullets or the clean-up on leaving does not count

Invariants:
- Typing touches only the drafts: saving a new node's title mid-edit would swap its id and drop the caret
- Model updates refresh the drafts only while focus is outside the card
- Ending the edit renders the bullets without the empty ones synchronously, because the card measures its text right after for the size to save

State:
- Title and bullet drafts, the edit count (zero again after leaving) and the pending caret position, per card

Facts:
- The title is a wrapping field but one line in the model: a pasted line break becomes a space
- Empty bullets and a leading dash or bullet sign are stripped on leaving
- Enter on an empty bullet only takes the focus away; leaving the card then drops the bullet and finishes the edit
- A new title is focused only once the card is measured, because React Flow keeps a new node hidden until then and a hidden input refuses focus
- Up and down arrows switch bullets only when the browser left the caret in place, that is on the first or last visual line

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](ArchitectureNodeCard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCardText`](#interface-useCardText) | function | ×1 | ×1 | A card's title and bullet drafts. Typing changes only the drafts: call `finishText` when the focus leaves the card for… | `src/frontend/features/editor/architecture/useCardText.ts:19-136` |

<a id="interface-useCardText"></a>

**`useCardText`** · `src/frontend/features/editor/architecture/useCardText.ts:19-136` · function · ×1 files · ×1 uses

```ts
export function useCardText(data: ArchitectureNodeData, { cardRef, isMeasured }: {
  cardRef: RefObject<HTMLDivElement | null>
  /** Whether React Flow has measured the card, which it keeps hidden and thus unfocusable until then. */
  isMeasured: boolean
})
```

A card's title and bullet drafts. Typing changes only the drafts: call `finishText` when the focus leaves the card for the text
to save. Saving earlier would give a new node its element id mid-edit and drop the caret.
