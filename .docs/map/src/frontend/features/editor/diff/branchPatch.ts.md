# `src/frontend/features/editor/diff/branchPatch.ts`

Parses a branch's diff from the backend into files for the diff view

The backend answers a factory task's or thread workspace's changes as one unified diff plus a list of files with line counts. This turns that answer into the per-file shape the diff components share with the folder diff.

Consumes:
- The backend's branch diff taken without renames, so that both sides of a section name one path
- The backend's list of files left out of the diff for their size, with their status; absent means none

Provides:
- Files in the backend's order; an unchanged file is the same object as before, so its rendered lines are not rebuilt
- A mark on each file that is too large to show, with its real status and no lines

Invariants:
- Reuse of the previous object requires an equal stamp (section text, or the status of a file left out) and equal line counts

Facts:
- A listed file with neither a section nor an entry among those left out, as when git quotes its name, gets status modified and no lines
- Binary files name no sides, so their path is taken as one half of the `diff --git` line, which holds only while both halves are the same path

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](useBranchDiff.ts.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../../mobile/review/DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiffFile`](#interface-BranchDiffFile) | interface | ×5 | ×10 | One file of a branch's diff, shaped like a changed file of a root diff. | `src/frontend/features/editor/diff/branchPatch.ts:9-20` |
| [`parseBranchDiff`](#interface-parseBranchDiff) | function | ×1 | ×1 | The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the diff… | `src/frontend/features/editor/diff/branchPatch.ts:64-78` |

<a id="interface-BranchDiffFile"></a>

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:9-20` · interface · ×5 files · ×10 uses

```ts
export interface BranchDiffFile
```

One file of a branch's diff, shaped like a changed file of a root diff.

<a id="interface-parseBranchDiff"></a>

**`parseBranchDiff`** · `src/frontend/features/editor/diff/branchPatch.ts:64-78` · function · ×1 files · ×1 uses

```ts
export function parseBranchDiff({ diff, files, omitted = [] }: Pick<BranchChanges, "diff" | "files" | "omitted">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[]
```

The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
diff without renames, so one path names one section). Files in `omitted` are too large to show.
A file equal to one in `previous` (path, counts, stamp) is that same object, so its rendered lines are not rebuilt.
