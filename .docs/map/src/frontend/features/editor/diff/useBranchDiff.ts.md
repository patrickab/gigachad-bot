# `src/frontend/features/editor/diff/useBranchDiff.ts`

Loads a branch's diff for a view, can keep it live, and runs the review comments on it.

Consumes:
- The caller's read of the branch's changes and, for a review, the caller's target and stored review notes
- For the live variant: the checkout watch's reports, and whether the page is visible and the app tab shown

Provides:
- The parsed files with the last read's error, read when first enabled and again when the revision changes
- A live variant that reads again on each reported change or save while shown, and every 2 s while the checkout is unwatched or the last read failed
- The review session over those files

Invariants:
- The read function has to keep its identity: a new one means another diff, so files and error are cleared and it is read at once
- An answer older than one already shown is ignored, as is one of a replaced read function

Facts:
- Files read last stay shown while disabled, while new ones load and when a later read fails; a first read that fails yields an empty file list with the error
- In the live variant reads run one at a time, because a read snapshots the whole checkout and can outlast the gap between changes
- When the live variant stops following it bumps the revision, so the diff is read again once shown, as nothing reports changes meanwhile

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](branchPatch.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/domain/readOneAtATime.ts`](../../../lib/domain/readOneAtATime.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useBranchReview`](#interface-useBranchReview) | function | ×3 | ×3 | The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`. | `src/frontend/features/editor/diff/useBranchDiff.ts:102-107` |
| [`useBranchDiff`](#interface-useBranchDiff) | function | ×2 | ×2 | The files of the diff `read` answers, undefined until the first answer. | `src/frontend/features/editor/diff/useBranchDiff.ts:27-68` |
| [`useLiveBranchDiff`](#interface-useLiveBranchDiff) | function | ×1 | ×1 | The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch… | `src/frontend/features/editor/diff/useBranchDiff.ts:71-99` |

<a id="interface-useBranchReview"></a>

**`useBranchReview`** · `src/frontend/features/editor/diff/useBranchDiff.ts:102-107` · function · ×3 files · ×3 uses

```ts
export function useBranchReview(storedNotes: StoredReviewNotes, files: BranchDiffFile[] | undefined, target: ReviewTarget)
```

The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`.

<a id="interface-useBranchDiff"></a>

**`useBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:27-68` · function · ×2 files · ×2 uses

```ts
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of the diff `read` answers, undefined until the first answer.

- Reads only while `isEnabled`, and again when `revision` changed; the files read last stay until the new ones arrive
- `read` must keep its identity: a new one means another diff

<a id="interface-useLiveBranchDiff"></a>

**`useLiveBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:71-99` · function · ×1 files · ×1 uses

```ts
export function useLiveBranchDiff(read: () => Promise<BranchChanges>, checkout: string | null, isShown: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch of `checkout` changes.
