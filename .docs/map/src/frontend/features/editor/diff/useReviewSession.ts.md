# `src/frontend/features/editor/diff/useReviewSession.ts`

?

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../factory/TaskDiff.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Draft`](#interface-Draft) | type | ×3 | ×7 | New note when noteId is null, otherwise an existing note. | `src/frontend/features/editor/diff/useReviewSession.ts:11` |
| [`NO_NOTES`](#interface-NO_NOTES) | constant | ×3 | ×3 |  | `src/frontend/features/editor/diff/useReviewSession.ts:20` |
| [`ReviewActions`](#interface-ReviewActions) | type | ×3 | ×6 |  | `src/frontend/features/editor/diff/useReviewSession.ts:13-18` |
| [`ReviewTarget`](#interface-ReviewTarget) | type | ×2 | ×2 | Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text. | `src/frontend/features/editor/diff/useReviewSession.ts:8` |
| [`useReviewSession`](#interface-useReviewSession) | function | ×2 | ×2 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:23-75` |

<a id="interface-Draft"></a>

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:11` · type · ×3 files · ×7 uses

```ts
export type Draft
```

New note when noteId is null, otherwise an existing note.

<a id="interface-NO_NOTES"></a>

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:20` · constant · ×3 files · ×3 uses

```ts
export const NO_NOTES: ReviewNote[]
```

<a id="interface-ReviewActions"></a>

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:13-18` · type · ×3 files · ×6 uses

```ts
export type ReviewActions
```

<a id="interface-ReviewTarget"></a>

**`ReviewTarget`** · `src/frontend/features/editor/diff/useReviewSession.ts:8` · type · ×2 files · ×2 uses

```ts
export type ReviewTarget
```

Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text.

<a id="interface-useReviewSession"></a>

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:23-75` · function · ×2 files · ×2 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.
