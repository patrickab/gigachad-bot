# `src/frontend/features/editor/diff/ReviewAnnotations.tsx`

The review comments of a diff: saved notes, the field to write one, and the button that hands the review over.

Used wherever a diff displays notes: under their line, above a file for outdated ones, and under the file tree for files no longer in the diff.

Consumes:
- The review session's actions; the text being typed is handed over only on save

Provides:
- A `data-review-note` marker on every saved note, which the jump between notes searches for
- Outdated notes show their original line number and quoted diff context
- A hand-over button with the note count, which shows nothing while there are no notes

State:
- The comment text and focus of the open editor, local to it: unmounting the editor loses unsaved text

Facts:
- Enter saves, Shift+Enter adds a line, and Enter during input-method composition does not save
- Escape discards the draft only while the textarea has focus, ahead of any enclosing overlay
- With a mouse a note's edit and delete buttons show on hover or focus; on a device without hover they stay visible

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Annotations`](#interface-Annotations) | function | ×2 | ×3 |  | `src/frontend/features/editor/diff/ReviewAnnotations.tsx:75-85` |
| [`ReviewButton`](#interface-ReviewButton) | function | ×2 | ×2 | Hands the comments of a diff over, from its top row. | `src/frontend/features/editor/diff/ReviewAnnotations.tsx:10-19` |

<a id="interface-Annotations"></a>

**`Annotations`** · `src/frontend/features/editor/diff/ReviewAnnotations.tsx:75-85` · function · ×2 files · ×3 uses

```tsx
export function Annotations({ notes, draft, showNewDraft, outdated, actions, className }: {
  notes: ReviewNote[]; draft: Draft | null; showNewDraft: boolean; outdated: boolean; actions: ReviewActions; className: string
})
```

<a id="interface-ReviewButton"></a>

**`ReviewButton`** · `src/frontend/features/editor/diff/ReviewAnnotations.tsx:10-19` · function · ×2 files · ×2 uses

```tsx
export function ReviewButton({ label, count, isBusy, onClick }: { label: string; count: number; isBusy: boolean; onClick: () => void })
```

Hands the comments of a diff over, from its top row.
