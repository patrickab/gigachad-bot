# `src/frontend/features/factory/taskReview.ts`

Holds a factory task's diff and the user's review comments on it, and sends them to its coder as one message

Connects the editor's branch diff and commenting to the factory, and is where both task screens get the diff. Comments are located on the diff, so pending ones keep it read whatever pane shows. The sent review opens a new round on a resting task; a running coder gets it as a follow-up, a coder waiting for an answer as that answer in the same round.

Consumes:
- The backend's diff of the task
- The editor's `useBranchDiff` and `useBranchReview`, which load the diff and hold notes, drafts and delivery
- Factory command `tasks.message`
- The caller's `refresh` of the task list

Provides:
- The task's diff, read while a diff pane is shown or comments are pending
- No files, no read and no error for a task that has not started
- Pending comments per task that survive moving between board and task
- A sent review reads the task list again at once, without the send waiting for it

Invariants:
- Sending is possible only while the factory accepts `tasks.message` for the task and the diff is read without error, so comments are not sent unlocated before the first read
- A task not known yet must have files undefined, not empty: an empty diff would enable sending before the first read
- A comment counts as pending once saved; an open draft alone does not keep the diff read

State:
- Comments are stored by the review session in the browser's `localStorage` under `diff-review:factory-task:<taskId>`

Facts:
- The diff read needs to know of comments and the review needs the diff, so the pending flag is set in state during render
- While a re-read is in flight, the files read before stay and sending uses them
- After a failed read sending stays off until a later read succeeds
- Besides being sent or removed by the user, comments are discarded when the task finishes while it is shown; a task opened already finished keeps them
- A failed send keeps the comments and reads nothing again

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskReview`](#interface-useTaskReview) | function | ×2 | ×2 | The diff of task `taskId` and the pending review comments on it, `task` undefined until the list has it, `refresh`… | `src/frontend/features/factory/taskReview.ts:28-59` |

<a id="interface-useTaskReview"></a>

**`useTaskReview`** · `src/frontend/features/factory/taskReview.ts:28-59` · function · ×2 files · ×2 uses

```ts
export function useTaskReview(taskId: string, task: FactoryTask | undefined, revision: number, isDiffPaneShown: boolean, refresh: () => Promise<void>)
```

The diff of task `taskId` and the pending review comments on it, `task` undefined until the list has it, `refresh` reading
the list again.

- The diff is read at `revision` while `isDiffPaneShown` or comments are pending
- A task that has not started (no factory state yet) has no diff base: no files, no read, no error
- Sendable while the core accepts `tasks.message` for the task and the diff is read without error
- A sent review clears the comments it sent and reads the list again, a failed one keeps them and reports the error
- Comments are discarded when the task finishes while it is shown, as its diff then no longer moves
