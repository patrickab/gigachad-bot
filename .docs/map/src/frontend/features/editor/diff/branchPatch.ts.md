# `src/frontend/features/editor/diff/branchPatch.ts`

Parses a branch's diff from the backend into files for the diff view

The backend answers a factory task's or thread workspace's changes as one unified diff plus a list of files with line counts. This turns that answer into the per-file shape the diff components share with the folder diff.

Consumes:
- The backend's branch diff taken without renames, so that both sides of a section name one path
- The backend's list of files left out of the diff for their size, with their status; absent means none

Provides:
- Files in the backend's order; an unchanged file is the same object as before, so its rendered lines are not rebuilt
- The previous list itself when every file is unchanged and in the same place, so a caller sees no change by identity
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

- [`src/frontend/features/editor/diff/useBranchDiff.ts`](useBranchDiff.ts.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../../mobile/review/DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiffFile`](#interface-BranchDiffFile) | interface | ×4 | ×10 |  | `src/frontend/features/editor/diff/branchPatch.ts:6-16` |
| [`parseBranchDiff`](#interface-parseBranchDiff) | function | ×1 | ×1 | The backend takes the diff without renames, so one path names one section | `src/frontend/features/editor/diff/branchPatch.ts:58-74` |

<a id="interface-BranchDiffFile"></a>

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:6-16` · interface · ×4 files · ×10 uses

```ts
export interface BranchDiffFile
```

<a id="interface-parseBranchDiff"></a>

**`parseBranchDiff`** · `src/frontend/features/editor/diff/branchPatch.ts:58-74` · function · ×1 files · ×1 uses

```ts
export function parseBranchDiff({ diff, files, omitted = [] }: Pick<BranchChanges, "diff" | "files" | "omitted">, previous: BranchDiffFile[] = []): BranchDiffFile[]
```

The backend takes the diff without renames, so one path names one section
