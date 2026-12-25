# `src/frontend/features/editor/architecture/useCardText.ts`

Text editing inside an architecture card: title and bullet drafts, caret moves and the text to save on leaving.

Consumes:
- The card's title and bullets from the model
- The surface's one-time claim that opens a freshly created card in title editing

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
- Focusing a new title is retried for a few frames, because React Flow keeps a new node hidden until it is measured and a hidden input refuses focus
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
| [`useCardText`](#interface-useCardText) | function | ×1 | ×1 | A card's text editor: the title and bullet drafts, moving the caret between them, and `finishText`, which the card… | `src/frontend/features/editor/architecture/useCardText.ts:19-149` |

<a id="interface-useCardText"></a>

**`useCardText`** · `src/frontend/features/editor/architecture/useCardText.ts:19-149` · function · ×1 files · ×1 uses

```ts
export function useCardText(data: ArchitectureNodeData, cardRef: RefObject<HTMLDivElement | null>)
```

A card's text editor: the title and bullet drafts, moving the caret between
them, and `finishText`, which the card calls once when the focus leaves it. Typing
only touches the drafts, so moving from the heading into the bullets never turns a new
node into an element mid-edit (that swaps its id and would drop the caret).
