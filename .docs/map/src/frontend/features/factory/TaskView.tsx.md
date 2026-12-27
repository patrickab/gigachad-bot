# `src/frontend/features/factory/TaskView.tsx`

Desktop screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside

Where a user follows and steers one background coding task: reads what the agent does, comments on its diff, retries or cancels it. It ties the separate readers of the task (list, last message, timeline, diff, session) together. The phone has a screen of its own over the same readers.

Consumes:
- The task's row from its repository's shared task list, which shows title, state and commands at once; a task in no list is its detail
- The task's detail from `tasks.get` (branch, session id, last message), read again when the row's revision text from `states.ts` changes
- The diff and the pending review comments from `useTaskReview`
- Factory commands `tasks.retry` and `tasks.cancel`

Provides:
- The factory tab's view of one task, with its commands and the diff review sent to the coder

Invariants:
- Retry, Cancel and messaging follow only the actions the factory lists for the task, never the state
- The screen must be keyed by task: the timeline hook keeps the entries of the id it was mounted with
- The handoff and the brief's final message are the factory's `lastMessage`, not the last coder entry of the timeline, which can be a commit message the coder was asked for
- The diff is read only while the Changes or Handoff pane is shown or review comments are pending
- The session is read only while the Session pane is shown, and its error is shown only then

State:
- Chosen pane, open agent panel and the cancel question live in the component

Facts:
- The session and the question about a selected passage wait for the detail: a row has neither session id nor branch
- Timeline and session follow the session's change notices, not the task's row; timeline and last message are read whichever pane is shown
- The handoff pane exists only while no runner holds the task and the coder has said something; otherwise the session shows instead
- The header has room for one error at a time, the command's first

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](AgentPanel.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](PreviewPane.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](TaskHandoff.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](TaskSession.tsx.md)
- [`src/frontend/features/factory/states.ts`](states.ts.md)
- [`src/frontend/features/factory/styles.ts`](styles.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](taskBrief.ts.md)
- [`src/frontend/features/factory/taskReview.ts`](taskReview.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../pi/ThreadAsk.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskView`](#interface-TaskView) | function | ×1 | ×1 | One task: its diff as the surface (or its preview, or its brief with what was said to and by its coder, `taskBrief`),… | `src/frontend/features/factory/TaskView.tsx:72-174` |

<a id="interface-TaskView"></a>

**`TaskView`** · `src/frontend/features/factory/TaskView.tsx:72-174` · function · ×1 files · ×1 uses

```tsx
export function TaskView({ repo, taskId, onBack }: {
  repo: string
  taskId: string
  onBack: () => void
})
```

One task: its diff as the surface (or its preview, or its brief with what was said to and by its coder, `taskBrief`), its timeline and a message box to its coder in the tab's file panel.

- The task comes from its repo's task list (`useFactoryTasks` keeps it current), undefined until the list has it
- The timeline is read on whenever the task moves and, while a runner holds it, on a poll; the diff follows its
  growth while the Changes or Handoff pane is shown or review comments are pending
- The session is read only while the Session pane is shown
- A command or message answers the task as the core has it then, the list is read again after it
- Review comments on the diff go out as one message with "Send review", the round it opens arrives the same way
