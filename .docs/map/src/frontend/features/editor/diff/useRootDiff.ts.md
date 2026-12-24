# `src/frontend/features/editor/diff/useRootDiff.ts`

Keeps the changed files and patches of a git checkout up to date by polling the backend

Data source of the folder diff: it asks for the list of changed files regularly and fetches a file's patch only when that file's stamp says it changed.

Consumes:
- The backend's changed-files list with one stamp per file, and its patch per file
- Whether the surrounding tab is in front or previewed, by the tab context's rule

Provides:
- The changes: undefined while loading, null when the directory cannot be read
- Parsed patches by path, each with the stamp it belongs to

Invariants:
- `root` must stay constant for one mount: old changes and patches are not reset
- An unchanged answer keeps the previous object, so patches are not queued again and the view does not re-render
- A patch keeps its lines array until its stamp changes

State:
- Changes and patches in the component; patches of files that left the diff are kept
- Patches that arrived but are not shown yet, held by the running load until its batch timer fires

Facts:
- It polls every 2 seconds only while shown, and loads at most 4 patches at a time per file list; requests still open for the previous list are not aborted
- Arrived patches are shown together, 50 ms after the first of them, because every state update compares all file sections
- When the file list changes, patches still loading and patches that arrived but are not shown yet are dropped; the next run fetches them again
- A patch that failed to load is not retried until the file's stamp changes, because the failure is stored under the current stamp
- After a first success, a failing poll keeps the last known changes and reports no error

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
| [`FilePatch`](#interface-FilePatch) | type | ×7 | ×7 |  | `src/frontend/features/editor/diff/useRootDiff.ts:9` |
| [`useRootDiff`](#interface-useRootDiff) | function | ×1 | ×1 | Poll the changed files of `root` and fetch each file's patch whenever its stamp changes. | `src/frontend/features/editor/diff/useRootDiff.ts:24-74` |

<a id="interface-FilePatch"></a>

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:9` · type · ×7 files · ×7 uses

```ts
export type FilePatch
```

<a id="interface-useRootDiff"></a>

**`useRootDiff`** · `src/frontend/features/editor/diff/useRootDiff.ts:24-74` · function · ×1 files · ×1 uses

```ts
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> }
```

Poll the changed files of `root` and fetch each file's patch whenever its stamp changes.

- `changes` is undefined while loading and null when the directory cannot be read
- `root` must stay constant for one mount: callers key the viewer by root
- A `revision` change restarts polling with an immediate run
- Polls only while its tab is frontmost or the tab picker previews it (always outside a tab); showing again starts with a run
