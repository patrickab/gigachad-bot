# `src/frontend/features/editor/diff/useRootDiff.ts`

Polls the changed files of a root and fetches each file's patch whenever its stamp changes.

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
| [`useRootDiff`](#interface-useRootDiff) | function | ×1 | ×1 | Poll the changed files of `root` and fetch each file's patch whenever its stamp changes. | `src/frontend/features/editor/diff/useRootDiff.ts:22-62` |

<a id="interface-FilePatch"></a>

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:9` · type · ×7 files · ×7 uses

```ts
export type FilePatch
```

<a id="interface-useRootDiff"></a>

**`useRootDiff`** · `src/frontend/features/editor/diff/useRootDiff.ts:22-62` · function · ×1 files · ×1 uses

```ts
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> }
```

Poll the changed files of `root` and fetch each file's patch whenever its stamp changes.

- `changes` is undefined while loading and null when the directory cannot be read
- `root` must stay constant for one mount: callers key the viewer by root
- A `revision` change restarts polling with an immediate run
- Polls only while its tab is frontmost or the tab picker previews it (always outside a tab); showing again starts with a run
