# `src/frontend/features/editor/diff/ReviewAnnotations.tsx`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)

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
