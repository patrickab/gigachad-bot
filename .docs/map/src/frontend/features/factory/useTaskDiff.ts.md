# `src/frontend/features/factory/useTaskDiff.ts`

A task's changes. Consumes the backend's task diff, read from the task's branch (its changed files with line counts and…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/useRootDiff.ts`](../editor/diff/useRootDiff.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/diff.ts`](../../lib/diff.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskDiff.tsx`](TaskDiff.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](TaskHandoff.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/factory/taskReview.ts`](taskReview.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskDiffFile`](#interface-TaskDiffFile) | interface | ×3 | ×4 | One file of a task's diff, shaped like a changed file of a root diff. | `src/frontend/features/factory/useTaskDiff.ts:13-22` |
| [`useTaskDiff`](#interface-useTaskDiff) | function | ×1 | ×1 | The files of task `taskId`'s diff, undefined until the first answer. | `src/frontend/features/factory/useTaskDiff.ts:81-107` |
| [`parseTaskDiff`](#interface-parseTaskDiff) | function | ×0 | ×0 | The `files` of a task diff answer, in its order, each with its section of the diff (the backend takes the diff without… | `src/frontend/features/factory/useTaskDiff.ts:61-73` |

<a id="interface-TaskDiffFile"></a>

**`TaskDiffFile`** · `src/frontend/features/factory/useTaskDiff.ts:13-22` · interface · ×3 files · ×4 uses

```ts
export interface TaskDiffFile
```

One file of a task's diff, shaped like a changed file of a root diff.

<a id="interface-useTaskDiff"></a>

**`useTaskDiff`** · `src/frontend/features/factory/useTaskDiff.ts:81-107` · function · ×1 files · ×1 uses

```ts
export function useTaskDiff(taskId: string, revision: number, started: boolean): { files: TaskDiffFile[] | undefined; error: string }
```

The files of task `taskId`'s diff, undefined until the first answer.

- Read on mount and again whenever `revision` changes, the shown files stay until the new ones arrive
- A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error

<a id="interface-parseTaskDiff"></a>

**`parseTaskDiff`** · `src/frontend/features/factory/useTaskDiff.ts:61-73` · function · ×0 files · ×0 uses

```ts
export function parseTaskDiff({ diff, files }: Pick<FactoryTaskDiff, "diff" | "files">, previous: readonly TaskDiffFile[] = []): TaskDiffFile[]
```

The `files` of a task diff answer, in its order, each with its section of the diff (the backend takes the
diff without renames, so one path names one section). A file equal to one in `previous` (path, counts, section) is
that same object, so its rendered lines are not rebuilt.
