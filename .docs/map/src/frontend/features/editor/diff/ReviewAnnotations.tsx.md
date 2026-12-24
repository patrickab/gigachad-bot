# `src/frontend/features/editor/diff/ReviewAnnotations.tsx`

Shows review notes and the note editor below a diff line, with edit and delete

Used wherever a diff displays notes: under their line, above a file for outdated ones, and under the file tree for files no longer in the diff.

Consumes:
- The review session's actions; the text being typed is handed over only on save

Provides:
- A `data-review-note` marker on every saved note, which the jump between notes searches for
- Outdated notes show their original line number and quoted diff context

State:
- The comment text and focus of the open editor, local to it: unmounting the editor loses unsaved text

Facts:
- Enter saves, Shift+Enter adds a line, and Enter during input-method composition is ignored
- Escape discards the draft only while the textarea has focus, ahead of any enclosing overlay

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Annotations`](#interface-Annotations) | function | ×3 | ×4 | Notes after one line, an open editor replaces the note it edits. | `src/frontend/features/editor/diff/ReviewAnnotations.tsx:64-74` |

<a id="interface-Annotations"></a>

**`Annotations`** · `src/frontend/features/editor/diff/ReviewAnnotations.tsx:64-74` · function · ×3 files · ×4 uses

```tsx
export function Annotations({ notes, draft, showNewDraft, outdated, actions, className }: {
  notes: ReviewNote[]; draft: Draft | null; showNewDraft: boolean; outdated: boolean; actions: ReviewActions; className: string
})
```

Notes after one line, an open editor replaces the note it edits.
