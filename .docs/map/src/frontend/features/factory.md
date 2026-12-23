# `src/frontend/features/factory`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`AgentPanel.tsx`](factory/AgentPanel.tsx.md)                       | A factory task's agent beside its diff: the timeline and a message box to the coder. |
| [`AgentWindow.tsx`](factory/AgentWindow.tsx.md)                     | A factory agent's floating window, opened by its handle `&lt;role>:&lt;id>` (contract agent-window): first the agent's… |
| [`ConfigDraft.tsx`](factory/ConfigDraft.tsx.md)                     | Editable generated `factory.yaml` of a repository without one, saved uncommitted into the checkout. |
| [`FactoryBoard.tsx`](factory/FactoryBoard.tsx.md)                   | The factory board: a repository's tasks as cards in state columns, with a resizable column gap. |
| [`FactorySettingsDialog.tsx`](factory/FactorySettingsDialog.tsx.md) | A repository's factory settings dialog: rounds, preview, the tier models and the tier of each role. |
| [`FactorySurface.tsx`](factory/FactorySurface.tsx.md)               | A repo's factory tab: the board, or one task's view when the workspace item names a task. |
| [`LazyFactory.ts`](factory/LazyFactory.ts.md)                       | The factory's client-only entry points for the app shell: the factory surface (board, task view) and the floating agent… |
| [`NewTaskDialog.tsx`](factory/NewTaskDialog.tsx.md)                 | The dialog that starts a lone factory task: title, request, images and a big model override. |
| [`PreviewPane.tsx`](factory/PreviewPane.tsx.md)                     | A factory task's preview: started on demand, polled until ready and shown in a frame. |
| [`ReviewStep.tsx`](factory/ReviewStep.tsx.md)                       | One review as a timeline row (a task's round or a wave), plus the row class strings and verdict the timelines share. |
| [`TaskDiff.tsx`](factory/TaskDiff.tsx.md)                           | A factory task's diff: its changed files in a sidebar card beside per-file diff sections with review comments. Works… |
| [`TaskHandoff.tsx`](factory/TaskHandoff.tsx.md)                     | ? |
| [`TaskSession.tsx`](factory/TaskSession.tsx.md)                     | A factory agent's session, read-only, drawn by the thread view's transcript (`features/pi/ThreadTranscript`), so there… |
| [`TaskTimeline.tsx`](factory/TaskTimeline.tsx.md)                   | A task's pipeline, compact: totals, then each round's trigger, messages, gates, review and merge. |
| [`TaskView.tsx`](factory/TaskView.tsx.md)                           | One factory task's screen: header with its state, panes (session, brief, handoff, changes, preview) and the agent panel. |
| [`WaveOutcome.tsx`](factory/WaveOutcome.tsx.md)                     | What happened to a wave as a whole on the board: its reviews, failed gate runs and merged range. Consumes the factory's… |
| [`WaveTree.tsx`](factory/WaveTree.tsx.md)                           | The tree of factory waves and their tasks: a container per track, milestone and wave. |
| [`items.ts`](factory/items.ts.md)                                   | ? |
| [`requestImages.tsx`](factory/requestImages.tsx.md)                 | Images attached to a factory request: picking and storing them, their paths appended to the text. |
| [`states.ts`](factory/states.ts.md)                                 | What the factory screens show of a task's state. Consumes the core's task (`state`, `interrupted`, `running`), provides… |
| [`styles.ts`](factory/styles.ts.md)                                 | Class strings shared by the factory screens so controls keep one shape. |
| [`taskBrief.ts`](factory/taskBrief.ts.md)                           | A task for its reader, as markdown (the task view's Brief pane). Consumes the core's task and its timeline… |
| [`taskReview.ts`](factory/taskReview.ts.md)                         | Review comments on a task's diff. Consumes the editor diff's review session (notes, drafts, delivery) and the core's… |
| [`usage.ts`](factory/usage.ts.md)                                   | Formats token counts and cost of factory tasks and waves for the timeline, board cards and wave containers. |
| [`useFactoryRepos.ts`](factory/useFactoryRepos.ts.md)               | The repositories registered with the factory, read once while enabled; empty while the backend is down. |
| [`useFactoryTasks.ts`](factory/useFactoryTasks.ts.md)               | Task and wave lists of the factory repos, shared by the board and the task view, and the starts still on their way.… |
| [`useTaskDiff.ts`](factory/useTaskDiff.ts.md)                       | A task's changes. Consumes the backend's task diff, read from the task's branch (its changed files with line counts and… |
| [`useTaskSession.ts`](factory/useTaskSession.ts.md)                 | A factory agent's session as a read-only transcript. Consumes `GET /api/threads/legacy/&lt;id>/items`… |
| [`useTaskTimeline.ts`](factory/useTaskTimeline.ts.md)               | A task's timeline. Consumes the core's `tasks.timeline` (the task's session as entries, read on from a cursor),… |
| [`waveTree.ts`](factory/waveTree.ts.md)                             | The board's waves. Consumes the factory's waves (`waves.list`), provides the column a wave's container sits in… |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/conversation/tools/`](conversation/tools.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/editor/diff/`](editor/diff.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAgentWindow`](factory/LazyFactory.ts.md#interface-LazyAgentWindow) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyFactorySurface`](factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |
| [`factoryItem`](factory/items.ts.md#interface-factoryItem) | function | ×1 | ×1 | Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given. | `src/frontend/features/factory/items.ts:7-9` |
| [`parseFactoryPath`](factory/items.ts.md#interface-parseFactoryPath) | function | ×1 | ×1 | Repo path and task a factory item's path names. | `src/frontend/features/factory/items.ts:12-15` |
| [`useFactoryRepos`](factory/useFactoryRepos.ts.md#interface-useFactoryRepos) | function | ×1 | ×1 | Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down. | `src/frontend/features/factory/useFactoryRepos.ts:16-29` |

**`LazyAgentWindow`** · `src/frontend/features/factory/LazyFactory.ts:14-17` · constant · ×1 files · ×1 uses

```ts
export const LazyAgentWindow
```

**`LazyFactorySurface`** · `src/frontend/features/factory/LazyFactory.ts:9-12` · constant · ×1 files · ×1 uses

```ts
export const LazyFactorySurface
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's bundle.

**`factoryItem`** · `src/frontend/features/factory/items.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function factoryItem(repo: string, taskId?: string): WorkspaceItem
```

Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given.

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×1 files · ×1 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

Repo path and task a factory item's path names.

**`useFactoryRepos`** · `src/frontend/features/factory/useFactoryRepos.ts:16-29` · function · ×1 files · ×1 uses

```ts
export function useFactoryRepos(enabled: boolean): (directory: string) => Promise<string>
```

Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down.
