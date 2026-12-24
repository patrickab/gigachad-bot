# `src/frontend/features/editor/diff/useReviewSession.ts`

Runs a diff's review: pending notes, the open draft, and sending the review to a receiver or the clipboard

Connects the notes a person writes in a diff with whoever should act on them. The receiver is supplied by the caller, for example a factory task or an agent thread.

Consumes:
- A review target with a send function, whether it can receive now, and optionally its own text format
- The changed files and patches, to give each note its current location when the target brings no text format of its own

Provides:
- Notes grouped by file, and the actions to write, edit and remove them
- Delivery with its sending, error and copied state

Invariants:
- The actions object stays the same across renders: the memoized file sections depend on it

State:
- Notes are stored per root in the browser; draft and delivery state live only in the component

Facts:
- A sent review removes exactly the note objects it sent, so a note added or edited while sending stays pending
- A clipboard copy keeps the notes, and so does a failed send
- Without a text format of the target's own, a patch whose stamp is older than the file's is not used to locate notes: they are exported as outdated
- Saving an existing note with empty text deletes it

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/ReviewAnnotations.tsx`](ReviewAnnotations.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Draft`](#interface-Draft) | type | ×3 | ×7 | New note when noteId is null, otherwise an existing note. | `src/frontend/features/editor/diff/useReviewSession.ts:17` |
| [`NO_NOTES`](#interface-NO_NOTES) | constant | ×3 | ×3 |  | `src/frontend/features/editor/diff/useReviewSession.ts:26` |
| [`ReviewActions`](#interface-ReviewActions) | type | ×3 | ×6 |  | `src/frontend/features/editor/diff/useReviewSession.ts:19-24` |
| [`ReviewTarget`](#interface-ReviewTarget) | type | ×3 | ×3 | Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text. | `src/frontend/features/editor/diff/useReviewSession.ts:14` |
| [`useReviewSession`](#interface-useReviewSession) | function | ×3 | ×3 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:29-81` |
| [`ReviewTargetChoice`](#interface-ReviewTargetChoice) | type | ×0 | ×0 | Receivers the user picks among, `send` delivers to `chosen`. | `src/frontend/features/editor/diff/useReviewSession.ts:11` |

<a id="interface-Draft"></a>

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:17` · type · ×3 files · ×7 uses

```ts
export type Draft
```

New note when noteId is null, otherwise an existing note.

<a id="interface-NO_NOTES"></a>

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:26` · constant · ×3 files · ×3 uses

```ts
export const NO_NOTES: ReviewNote[]
```

<a id="interface-ReviewActions"></a>

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:19-24` · type · ×3 files · ×6 uses

```ts
export type ReviewActions
```

<a id="interface-ReviewTarget"></a>

**`ReviewTarget`** · `src/frontend/features/editor/diff/useReviewSession.ts:14` · type · ×3 files · ×3 uses

```ts
export type ReviewTarget
```

Review delivery callback and receiver availability, `format` replaces `formatReview` as the sent text.

<a id="interface-useReviewSession"></a>

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:29-81` · function · ×3 files · ×3 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.

<a id="interface-ReviewTargetChoice"></a>

**`ReviewTargetChoice`** · `src/frontend/features/editor/diff/useReviewSession.ts:11` · type · ×0 files · ×0 uses

```ts
export type ReviewTargetChoice
```

Receivers the user picks among, `send` delivers to `chosen`.
