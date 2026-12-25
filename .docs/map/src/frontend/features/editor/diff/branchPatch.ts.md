# `src/frontend/features/editor/diff/branchPatch.ts`

Parses a branch's diff from the backend into files for the diff view, and writes the text of its review

The backend answers a factory task's or thread workspace's changes as one unified diff plus a list of files with line counts. This turns that answer into the per-file shape the diff components share with the folder diff.

Consumes:
- The backend's branch diff taken without renames, so that both sides of a section name one path

Provides:
- Files in the backend's order; an unchanged file is the same object as before, so its rendered lines are not rebuilt
- A review message with one block per note in path and line order: location, quoted line, comment

Invariants:
- Reuse of the previous object requires equal section text and equal line counts

Facts:
- A listed file without a section, because the diff was cut before it or git wrote its non-ASCII path quoted and escaped, gets status modified, an empty stamp and no lines
- Binary files name no sides, so their path is taken as one half of the `diff --git` line, which holds only while both halves are the same path
- The branch review keeps the line a note was written on even when the diff moved, and it leaves out a note's selected text; the folder diff's review format gives the current line where it finds it, and includes the selected text
- The quote's fence is made longer than any backtick run in the line, so the quoted code cannot close it

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](review.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](useRootDiff.ts.md)
- [`src/frontend/lib/diff.ts`](../../../lib/diff.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](BranchDiff.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](../../factory/useTaskDiff.ts.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../../mobile/review/DiffView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchDiffFile`](#interface-BranchDiffFile) | interface | ×7 | ×16 | One file of a branch's diff, shaped like a changed file of a root diff. | `src/frontend/features/editor/diff/branchPatch.ts:11-20` |
| [`formatBranchReview`](#interface-formatBranchReview) | function | ×3 | ×3 | The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted line… | `src/frontend/features/editor/diff/branchPatch.ts:83-91` |
| [`parseBranchDiff`](#interface-parseBranchDiff) | function | ×3 | ×3 | The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the diff… | `src/frontend/features/editor/diff/branchPatch.ts:59-71` |

<a id="interface-BranchDiffFile"></a>

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:11-20` · interface · ×7 files · ×16 uses

```ts
export interface BranchDiffFile
```

One file of a branch's diff, shaped like a changed file of a root diff.

<a id="interface-formatBranchReview"></a>

**`formatBranchReview`** · `src/frontend/features/editor/diff/branchPatch.ts:83-91` · function · ×3 files · ×3 uses

```ts
export function formatBranchReview(notes: readonly ReviewNote[]): string
```

The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted
line as a fenced snippet, the comment. A comment keeps the line it was written on, also when the diff moved since.

<a id="interface-parseBranchDiff"></a>

**`parseBranchDiff`** · `src/frontend/features/editor/diff/branchPatch.ts:59-71` · function · ×3 files · ×3 uses

```ts
export function parseBranchDiff({ diff, files }: Pick<FactoryTaskDiff, "diff" | "files">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[]
```

The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
diff without renames, so one path names one section). A file equal to one in `previous` (path, counts, section) is
that same object, so its rendered lines are not rebuilt.
