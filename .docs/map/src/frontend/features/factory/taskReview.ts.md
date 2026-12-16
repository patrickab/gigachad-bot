# `src/frontend/features/factory/taskReview.ts`

Review comments on a task's diff. Consumes the editor diff's review session (notes, drafts, delivery) and the core's…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/review.ts`](../editor/diff/review.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/useTaskDiff.ts`](useTaskDiff.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskReview`](#interface-useTaskReview) | function | ×1 | ×1 | Pending review comments of task `taskId` on its diff `files`, shown as `state`. | `src/frontend/features/factory/taskReview.ts:44-66` |
| [`formatTaskReview`](#interface-formatTaskReview) | function | ×0 | ×0 | The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted line… | `src/frontend/features/factory/taskReview.ts:22-30` |

<a id="interface-useTaskReview"></a>

**`useTaskReview`** · `src/frontend/features/factory/taskReview.ts:44-66` · function · ×1 files · ×1 uses

```ts
export function useTaskReview(taskId: string, state: FactoryShownState | undefined, canSend: boolean, files: TaskDiffFile[] | undefined)
```

Pending review comments of task `taskId` on its diff `files`, shown as `state`.

- Sendable while `canSend`: the core accepts `tasks.message` for the task
- A sent review clears the comments it sent, a failed one keeps them and reports the error
- Comments are discarded when the task finishes while it is shown, as its diff then no longer moves

<a id="interface-formatTaskReview"></a>

**`formatTaskReview`** · `src/frontend/features/factory/taskReview.ts:22-30` · function · ×0 files · ×0 uses

```ts
export function formatTaskReview(notes: readonly ReviewNote[]): string
```

The message of a review: a first line, then one block per comment in path and line order: `path:line`, the quoted
line as a fenced snippet, the comment. A comment keeps the line it was written on, also when the diff moved since.
