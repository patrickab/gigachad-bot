# `src/frontend/features/factory/useTaskDiff.ts`

Loads the files a factory task has changed, uncommitted work included, ready for the diff view

Consumes:
- The backend's task diff: changed files with line counts and one unified diff against the task's base

Provides:
- Parsed diff files that stay on screen until newer ones arrive

Facts:
- A task without a factory state has no base to compare with: it gives an empty list without asking the backend
- The caller decides when to read again by changing the revision; nothing is polled
- A failed first read gives an empty list with an error, not a lasting loading state

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskDiff`](#interface-useTaskDiff) | function | ×2 | ×2 | The files of task `taskId`'s diff, undefined until the first answer. | `src/frontend/features/factory/useTaskDiff.ts:14-40` |

<a id="interface-useTaskDiff"></a>

**`useTaskDiff`** · `src/frontend/features/factory/useTaskDiff.ts:14-40` · function · ×2 files · ×2 uses

```ts
export function useTaskDiff(taskId: string, revision: number, started: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of task `taskId`'s diff, undefined until the first answer.

- Read on mount and again whenever `revision` changes, the shown files stay until the new ones arrive
- A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error
