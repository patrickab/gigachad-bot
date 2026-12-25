# `src/frontend/features/editor/diff/useRootDiff.ts`

Keeps the changed files and patches of a git checkout up to date by polling the backend

Data source of the folder diff: it asks for the list of changed files regularly and fetches a file's patch when that file's stamp says it changed or the last request for it failed.

Consumes:
- The backend's changed-files list with one stamp per file, and its patch per file
- Whether the surrounding tab is in front or previewed, by the tab context's rule

Provides:
- The changes: undefined while loading, null when the directory cannot be read
- Parsed patches by path, each with the stamp it belongs to and whether its request failed
- A failed patch is requested again by later polls until it loads

Invariants:
- `root` must stay constant for one mount: old changes and patches are not reset
- An unchanged answer keeps the previous object unless a failed patch is due for a retry, so without failures patches are not queued again and the view does not re-render
- A retry of an unchanged listing starts only once every patch of the running fetch is shown, so the next poll neither cancels nor doubles a slow request
- A loaded patch keeps its lines array until its stamp changes

State:
- Changes and patches in the component; patches of files that left the diff are kept
- Patches that arrived but are not shown yet, held by the running load until its batch timer fires
- A ref counting the running fetch's patches not shown yet, which blocks retries while above zero

Facts:
- It polls every 2 seconds only while shown, and loads at most 4 patches at a time per file list; requests still open for the previous list are not aborted
- Arrived patches are shown together, 50 ms after the first of them, because every state update compares all file sections
- When the file list changes, patches still loading and patches that arrived but are not shown yet are dropped; the next run fetches them again
- While a patch keeps failing, each successful poll after a finished fetch hands out a new `changes` object, so the view re-renders
- After a first success, a failing poll keeps the last known changes and reports no error
- In tests with fake timers, time must advance in several `act` calls shorter than a poll: effects run only when `act` ends

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](branchPatch.ts.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilePatch`](#interface-FilePatch) | type | ×7 | ×7 |  | `src/frontend/features/editor/diff/useRootDiff.ts:11` |
| [`useRootDiff`](#interface-useRootDiff) | function | ×1 | ×1 | Poll the changed files of `root` and fetch each file's patch whenever its stamp changes. | `src/frontend/features/editor/diff/useRootDiff.ts:27-89` |

<a id="interface-FilePatch"></a>

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:11` · type · ×7 files · ×7 uses

```ts
export type FilePatch
```

<a id="interface-useRootDiff"></a>

**`useRootDiff`** · `src/frontend/features/editor/diff/useRootDiff.ts:27-89` · function · ×1 files · ×1 uses

```ts
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> }
```

Poll the changed files of `root` and fetch each file's patch whenever its stamp changes.

- `changes` is undefined while loading and null when the directory cannot be read
- A patch that failed to load is fetched again by the later polls until it loads
- `root` must stay constant for one mount: callers key the viewer by root
- A `revision` change restarts polling with an immediate run
- Polls only while its tab is frontmost or the tab picker previews it (always outside a tab); showing again starts with a run
