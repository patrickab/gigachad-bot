# `src/frontend/features/factory/useTaskDiff.ts`

Loads the files a factory task has changed, uncommitted work included, ready for the diff view

Consumes:
- The backend's task diff: changed files with line counts and one unified diff against the task's base

Provides:
- Parsed diff files that stay held while not needed and until newer ones arrive
- No read while the caller says the diff is not needed; once needed, a read only if the revision differs from the one read last

Facts:
- `started` false (a known task without a factory state) has no base to compare with: it gives an empty list without asking the backend
- `started` undefined (task not known yet) reads nothing and leaves the files undefined
- The caller decides when to read again by changing the revision; nothing is polled
- Ceasing to need the diff neither cancels a pending read nor repeats it later
- A failed first read gives an empty list with an error, not a lasting loading state

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/taskReview.ts`](taskReview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskDiff`](#interface-useTaskDiff) | function | ×1 | ×1 | The files of task `taskId`'s diff, undefined until the first answer. | `src/frontend/features/factory/useTaskDiff.ts:16-45` |

<a id="interface-useTaskDiff"></a>

**`useTaskDiff`** · `src/frontend/features/factory/useTaskDiff.ts:16-45` · function · ×1 files · ×1 uses

```ts
export function useTaskDiff(taskId: string, revision: number, started: boolean | undefined, isNeeded: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of task `taskId`'s diff, undefined until the first answer.

- Read only while `isNeeded`: when first needed and whenever `revision` differs from the one read last
- The files read last stay held while not needed and until the new ones arrive
- A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error
- While `started` is undefined (the task is not known yet) nothing is read and the files stay undefined
