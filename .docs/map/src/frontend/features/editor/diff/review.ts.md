# `src/frontend/features/editor/diff/review.ts`

Review notes on diff lines: anchoring, finding the line again after changes, storage and review text

A diff keeps changing while a person reviews it, so a note remembers its line's text and neighbours instead of trusting the line number. This file finds the line again, words the review message of every diff view (folder, factory task, thread workspace), and keeps pending notes in the browser.

Consumes:
- Parsed patch lines with old and new line numbers

Provides:
- Relocation of a note by its line text and the surrounding lines of the same side
- A review text with the current location, quoted diff and full selected text per note; it names the old side for removed lines and marks notes it cannot place as outdated

Invariants:
- An ambiguous match yields no location, nor does one without a matching neighbour when the note recorded neighbours: the note is then shown as outdated; one matching neighbour is enough, so a note can land on a similar line
- Quotes stay within one hunk and keep their diff prefixes, which relocation relies on to tell the sides apart
- A code block's fence is longer than any backtick run in its text, so quoted or selected markdown cannot close it

State:
- Pending notes in the browser's localStorage under `diff-review:<root>`, one list per root; the key is removed when no notes are left

Facts:
- `quoteIndex` can be missing in stored notes; the target is then derived from the quote, and only when exactly one quoted line matches
- Stored notes are checked only for being an array, so a changed note shape has to stay readable
- Unreadable storage counts as no notes
- A note over several lines is anchored at the last selected one; the others reach the message through the selected text

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](diffTree.tsx.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../../mobile/review/DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReviewNote`](#interface-ReviewNote) | interface | ×6 | ×17 |  | `src/frontend/features/editor/diff/review.ts:24-27` |
| [`ReviewSide`](#interface-ReviewSide) | type | ×3 | ×4 |  | `src/frontend/features/editor/diff/review.ts:9` |
| [`NoteAnchor`](#interface-NoteAnchor) | interface | ×2 | ×2 | Original line identity and quoted diff context. | `src/frontend/features/editor/diff/review.ts:12-22` |
| [`anchorAt`](#interface-anchorAt) | function | ×2 | ×3 | Anchor at `lines[index]`, quoting neighbours within the same hunk. | `src/frontend/features/editor/diff/review.ts:34-45` |
| [`locateNote`](#interface-locateNote) | function | ×2 | ×3 | Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated. | `src/frontend/features/editor/diff/review.ts:48-82` |
| [`formatReview`](#interface-formatReview) | function | ×1 | ×1 | Format current locations and context, explicitly marking unresolved original locations. | `src/frontend/features/editor/diff/review.ts:92-106` |
| [`useReviewNotes`](#interface-useReviewNotes) | function | ×1 | ×1 | Persist pending notes per worktree across remounts and reloads. | `src/frontend/features/editor/diff/review.ts:125-136` |
| [`discardReviewNotes`](#interface-discardReviewNotes) | function | ×0 | ×0 | Discard pending notes for a removed worktree. | `src/frontend/features/editor/diff/review.ts:120-122` |

<a id="interface-ReviewNote"></a>

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:24-27` · interface · ×6 files · ×17 uses

```ts
export interface ReviewNote extends NoteAnchor
```

<a id="interface-ReviewSide"></a>

**`ReviewSide`** · `src/frontend/features/editor/diff/review.ts:9` · type · ×3 files · ×4 uses

```ts
export type ReviewSide
```

<a id="interface-NoteAnchor"></a>

**`NoteAnchor`** · `src/frontend/features/editor/diff/review.ts:12-22` · interface · ×2 files · ×2 uses

```ts
export interface NoteAnchor
```

Original line identity and quoted diff context.

<a id="interface-anchorAt"></a>

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:34-45` · function · ×2 files · ×3 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

Anchor at `lines[index]`, quoting neighbours within the same hunk.

<a id="interface-locateNote"></a>

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:48-82` · function · ×2 files · ×3 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated.

<a id="interface-formatReview"></a>

**`formatReview`** · `src/frontend/features/editor/diff/review.ts:92-106` · function · ×1 files · ×1 uses

```ts
export function formatReview(notes: ReviewNote[], patches: Record<string, PatchLine[] | null | undefined>): string
```

Format current locations and context, explicitly marking unresolved original locations.

<a id="interface-useReviewNotes"></a>

**`useReviewNotes`** · `src/frontend/features/editor/diff/review.ts:125-136` · function · ×1 files · ×1 uses

```ts
export function useReviewNotes(root: string)
```

Persist pending notes per worktree across remounts and reloads.

<a id="interface-discardReviewNotes"></a>

**`discardReviewNotes`** · `src/frontend/features/editor/diff/review.ts:120-122` · function · ×0 files · ×0 uses

```ts
export function discardReviewNotes(root: string): void
```

Discard pending notes for a removed worktree.
