# `src/frontend/features/mobile/factory/TaskScreen.tsx`

The phone's page of one factory task: session, brief, handoff and changes, with actions and messages.

Consumes:
- The factory data of the opened task, its agent session, timeline and review
- The `tasks.message` action, offered while the task's actions include it
- The phone's diff view, transcript rows and message composer

Provides:
- Reading a task, commenting on its changes, retrying or cancelling it and messaging or answering its coder from the phone

State:
- The chosen pane; unsent text in the phone's drafts under `task:<id>`

Facts:
- Until a pane is picked, a task that stopped with a last message opens on the handoff, otherwise on the session
- The handoff pane exists only while the task is not running
- The message field is hidden on the changes pane
- Choosing the changes pane starts the `open_diff` interaction, choosing another cancels it

## Directory

- [`src/frontend/features/mobile/factory/`](../factory.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/factory/states.ts`](../../factory/states.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](../../factory/taskBrief.ts.md)
- [`src/frontend/features/factory/taskReview.ts`](../../factory/taskReview.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../../factory/useFactoryTasks.ts.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../../factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../../factory/useTaskTimeline.ts.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/factory/retryCancelMenu.tsx`](retryCancelMenu.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](../review/DiffView.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](../thread/ImageViewer.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../thread/TranscriptList.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/m/task/page.tsx`](../../../app/m/task/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskScreen`](#interface-TaskScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` |

<a id="interface-TaskScreen"></a>

**`TaskScreen`** · `src/frontend/features/mobile/factory/TaskScreen.tsx:44-96` · function · ×1 files · ×1 uses

```tsx
export function TaskScreen({ repo, taskId }: { repo: string; taskId: string })
```
