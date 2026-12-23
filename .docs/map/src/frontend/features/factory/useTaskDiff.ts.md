# `src/frontend/features/factory/useTaskDiff.ts`

A task's changes. Consumes the backend's task diff, read from the task's branch (its changed files with line counts and…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskDiff`](#interface-useTaskDiff) | function | ×1 | ×1 | The files of task `taskId`'s diff, undefined until the first answer. | `src/frontend/features/factory/useTaskDiff.ts:14-40` |

<a id="interface-useTaskDiff"></a>

**`useTaskDiff`** · `src/frontend/features/factory/useTaskDiff.ts:14-40` · function · ×1 files · ×1 uses

```ts
export function useTaskDiff(taskId: string, revision: number, started: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of task `taskId`'s diff, undefined until the first answer.

- Read on mount and again whenever `revision` changes, the shown files stay until the new ones arrive
- A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error
