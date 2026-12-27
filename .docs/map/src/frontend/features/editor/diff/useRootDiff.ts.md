# `src/frontend/features/editor/diff/useRootDiff.ts`

Keeps the changed files and patches of a git checkout up to date for the folder diff, without polling while idle

Data source of the folder diff: it reads the list of changed files when the view becomes visible and whenever the backend's checkout watch reports a change or a further save, and fetches a file's patch when that file's stamp says it changed or the last request for it failed.

Consumes:
- The backend's changed-files list with one stamp per file, and its patch per file
- The checkout watch's reports: changed, saved again, not watched
- Whether the page is visible and the surrounding tab is in front or previewed, by the tab context's rule

Provides:
- The changes: undefined while loading, null when the directory cannot be read
- Parsed patches by path, each with the stamp it belongs to and whether its request failed
- A failed list or patch is requested again every 2 seconds until it loads

Invariants:
- `root` must stay constant for one mount: old changes and patches are not reset, and the read queue keeps the first root
- List reads never overlap within a mount, also across hiding and a new `revision`; requests during a read become one more read after it
- A hidden view starts no read, not even one asked for before it was hidden
- An unchanged answer keeps the previous object unless a failed patch is due for a retry, so without failures patches are not queued again and the view does not re-render
- A retry of an unchanged listing starts only once every patch of the running fetch is shown, so the next poll neither cancels nor doubles a slow request
- A loaded patch keeps its lines array until its stamp changes

State:
- Changes, patches, whether the last list read failed and whether the server leaves the checkout unwatched, in the component; patches of files that left the diff are kept
- Patches that arrived but are not shown yet, held by the running load until its batch timer fires
- A ref counting the running fetch's patches not shown yet, which blocks retries while above zero

Facts:
- The 2 second poll runs only while the checkout is unwatched, the last list read failed or a listed file's patch failed; a permanently failing patch therefore keeps it running
- A change report ends the unwatched state: it also comes after a reconnect, when the server says anew whether it watches
- Opening a view usually reads the list twice: at once, and when the server reports that its watch runs
- It loads at most 4 patches at a time per file list; requests still open for the previous list are not aborted
- Arrived patches are shown together, 50 ms after the first of them, because every state update compares all file sections
- When the file list changes, patches still loading and patches that arrived but are not shown yet are dropped; the next run fetches them again
- After a first success, a failing list read keeps the last known changes and reports no error
- In tests with fake timers, time must advance in several `act` calls shorter than a poll: effects run only when `act` ends

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)
- [`src/frontend/lib/latexBuildQueue.ts`](../../../lib/latexBuildQueue.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffSurface.tsx`](DiffSurface.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)
- [`src/frontend/features/editor/diff/FileSection.tsx`](FileSection.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](branchPatch.ts.md)
- [`src/frontend/features/editor/diff/diffSelection.ts`](diffSelection.ts.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](useBranchDiff.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](useReviewSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilePatch`](#interface-FilePatch) | type | ×6 | ×7 |  | `src/frontend/features/editor/diff/useRootDiff.ts:14` |
| [`useRootDiff`](#interface-useRootDiff) | function | ×1 | ×1 | Follow the changed files of `root` and fetch each file's patch whenever its stamp changes. | `src/frontend/features/editor/diff/useRootDiff.ts:34-134` |

<a id="interface-FilePatch"></a>

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:14` · type · ×6 files · ×7 uses

```ts
export type FilePatch
```

<a id="interface-useRootDiff"></a>

**`useRootDiff`** · `src/frontend/features/editor/diff/useRootDiff.ts:34-134` · function · ×1 files · ×1 uses

```ts
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> }
```

Follow the changed files of `root` and fetch each file's patch whenever its stamp changes.

- `changes` is undefined while loading and null when the directory cannot be read
- A list or patch that failed to load is asked for again every 2 s until it loads
- `root` must stay constant for one mount: callers key the viewer by root
- Reads when it becomes visible, on a `revision` change, on window focus, and on every report of the checkout watch
- Reads only while the page is visible and its tab is frontmost or previewed by the tab picker (always outside a tab)
- List reads never overlap: what asks during one gets one more read after it
