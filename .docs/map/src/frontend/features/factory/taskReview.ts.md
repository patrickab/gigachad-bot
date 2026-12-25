# `src/frontend/features/factory/taskReview.ts`

Collects a user's review comments on a factory task's diff and sends them to its coder as one message

Connects the editor's general diff commenting to the factory. The sent review opens a new round on a resting task; a running coder gets it as a follow-up, a coder waiting for an answer as that answer in the same round.

Consumes:
- The editor's review session, which holds notes, drafts and delivery
- Factory command `tasks.message`

Provides:
- Pending comments per task that survive moving between board and task

Invariants:
- Sending is possible only while the factory accepts `tasks.message` for the task

State:
- Comments are stored by the review session in the browser's `localStorage` under `diff-review:factory-task:<taskId>`

Facts:
- Besides being sent or removed by the user, comments are discarded when the task finishes while it is shown; a task opened already finished keeps them
- A failed send keeps the comments

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../mobile/factory/TaskScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTaskReview`](#interface-useTaskReview) | function | ×2 | ×2 | Pending review comments of task `taskId` on its diff `files`, shown as `state`. | `src/frontend/features/factory/taskReview.ts:23-45` |

<a id="interface-useTaskReview"></a>

**`useTaskReview`** · `src/frontend/features/factory/taskReview.ts:23-45` · function · ×2 files · ×2 uses

```ts
export function useTaskReview(taskId: string, state: FactoryShownState | undefined, canSend: boolean, files: BranchDiffFile[] | undefined)
```

Pending review comments of task `taskId` on its diff `files`, shown as `state`.

- Sendable while `canSend`: the core accepts `tasks.message` for the task
- A sent review clears the comments it sent, a failed one keeps them and reports the error
- Comments are discarded when the task finishes while it is shown, as its diff then no longer moves
