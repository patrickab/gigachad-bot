# `src/frontend/features/factory/TaskView.tsx`

Screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside

Where a user follows and steers one background coding task: reads what the agent does, comments on its diff, retries or cancels it. It ties the separate readers of the task (list, timeline, diff, session) together, so each reads again when the task moves.

Consumes:
- The task from its repository's shared task list; nothing shows until that list holds it
- Factory commands `tasks.retry` and `tasks.cancel`

Provides:
- A revision text that changes when a task's state, round, runner or output grows, used to trigger re-reads here and in the agent window

Invariants:
- Retry, Cancel and messaging follow only the actions the factory lists for the task, never the state
- The screen must be keyed by task: the timeline and session readers keep the id they were mounted with

State:
- Chosen pane, open agent panel and the cancel question live in the component

Facts:
- The session reader keeps the session id of the first render: a screen mounted before the task list holds the task binds it to an empty id
- Session, timeline and diff are read whichever pane is shown
- The diff is read on mount and again whenever the timeline gains entries, so opening a task with history reads it twice
- The handoff pane exists only while no runner holds the task and the coder has said something; otherwise the session shows instead
- The header has room for one error at a time, the command's first

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/InlineConfirm.tsx`](../../components/ui/InlineConfirm.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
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
- [`src/frontend/features/factory/useTaskDiff.ts`](useTaskDiff.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](useTaskTimeline.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentWindow.tsx`](AgentWindow.tsx.md)
- [`src/frontend/features/factory/FactorySurface.tsx`](FactorySurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskView`](#interface-TaskView) | function | ×1 | ×1 | One task: its diff as the surface (or its preview, or its brief with what was said to and by its coder, `taskBrief`),… | `src/frontend/features/factory/TaskView.tsx:66-161` |
| [`taskRevision`](#interface-taskRevision) | function | ×1 | ×2 | What moves when the task's session grows: its state, its runner and its usage. | `src/frontend/features/factory/TaskView.tsx:50-53` |
| [`taskCommands`](#interface-taskCommands) | function | ×0 | ×0 | The commands the header offers: those of the task `actions` the core accepts now. | `src/frontend/features/factory/TaskView.tsx:45-47` |

<a id="interface-TaskView"></a>

**`TaskView`** · `src/frontend/features/factory/TaskView.tsx:66-161` · function · ×1 files · ×1 uses

```tsx
export function TaskView({ repo, taskId, onBack }: {
  repo: string
  taskId: string
  onBack: () => void
})
```

One task: its diff as the surface (or its preview, or its brief with what was said to and by its coder, `taskBrief`), its timeline and a message box to its coder in the tab's file panel.

- The task comes from its repo's task list (`useFactoryTasks` keeps it current), undefined until the list has it
- The timeline is read on whenever the task moves and, while a runner holds it, on a poll; the diff whenever the
  timeline grows
- A command or message answers the task as the core has it then, the list is read again after it
- Review comments on the diff go out as one message with "Send review", the round it opens arrives the same way

<a id="interface-taskRevision"></a>

**`taskRevision`** · `src/frontend/features/factory/TaskView.tsx:50-53` · function · ×1 files · ×2 uses

```tsx
export function taskRevision(task: FactoryTask | undefined): string
```

What moves when the task's session grows: its state, its runner and its usage.

<a id="interface-taskCommands"></a>

**`taskCommands`** · `src/frontend/features/factory/TaskView.tsx:45-47` · function · ×0 files · ×0 uses

```tsx
export function taskCommands(actions: readonly FactoryTaskAction[]): Record<FactoryTaskCommand, boolean>
```

The commands the header offers: those of the task `actions` the core accepts now.
