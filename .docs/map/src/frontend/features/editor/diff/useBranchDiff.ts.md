# `src/frontend/features/editor/diff/useBranchDiff.ts`

Loads a branch's diff for a view and runs the review comments on it.

Consumes:
- The caller's read of the branch's changes and the caller's target for a review
- The stored review notes the caller holds

Provides:
- The parsed files, read when first enabled and when the revision changes, not on a timer
- The review session over those files

Invariants:
- The read function has to keep its identity, a new one is read at once

Facts:
- Files read last stay shown while disabled, while new ones load and when a later read fails

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/branchPatch.ts`](branchPatch.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useBranchDiff`](#interface-useBranchDiff) | function | ×3 | ×3 | The files of the diff `read` answers, undefined until the first answer. | `src/frontend/features/editor/diff/useBranchDiff.ts:22-56` |
| [`useBranchReview`](#interface-useBranchReview) | function | ×3 | ×3 | The review of `files` as the diff views take it: comments kept under `key`, sent to `target`. | `src/frontend/features/editor/diff/useBranchDiff.ts:59-64` |

<a id="interface-useBranchDiff"></a>

**`useBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:22-56` · function · ×3 files · ×3 uses

```ts
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of the diff `read` answers, undefined until the first answer.

- Read only while `isEnabled`: when first enabled and whenever `revision` differs from the one read last
- The files read last stay held while disabled and until the new ones arrive
- `read` has to keep its identity: a new one is another diff, read at once, and the files of the former one are dropped

<a id="interface-useBranchReview"></a>

**`useBranchReview`** · `src/frontend/features/editor/diff/useBranchDiff.ts:59-64` · function · ×3 files · ×3 uses

```ts
export function useBranchReview(key: string, files: BranchDiffFile[] | undefined, target: ReviewTarget)
```

The review of `files` as the diff views take it: comments kept under `key`, sent to `target`.
