# `src/frontend/features/factory`

Desktop screens of the agent factory: start, follow, review and steer a repository's background coding tasks.

The agent factory runs coding agents in the background, checks their work and merges it. Here the user sees which work waits on them, reads what an agent did, comments on its changes, tries a preview of the result and chooses which models the factory may use and the big model of a new task; a repository's own settings come from its committed `factory.yaml`, and the factory refuses to save them from here. A task is one piece of coding work; a wave is a group of tasks reviewed and merged together.

A factory tab names a repository and optionally a task, and `FactorySurface.tsx` shows the board or that task's screen accordingly. Both take their data from `useFactoryTasks.ts`, which reads the task and wave lists through the frontend's shared factory reads: one read for all views of a repository, repeated when the backend reports a change, as soon as a view is visible, and after the user's own starts and commands. The task screen adds the task's history and agent session, polled while an agent works, and reloads the diff whenever the history grows; messages and review comments go back to the factory as text for the coder. After a failed read the last known data stays on screen beside the error, and a refused start stays on the board as a card until it is retried or dismissed, or the page is reloaded.

## Boundaries

- The app shell loads these screens only through `LazyFactory.ts`: a static import puts the board, task screen and dialogs in the start page's bundle
- Whether a task can be messaged, retried, cancelled or deleted comes from the factory with the task, never derived here from its state

## Where to change

- Show a new task state, or change its wording, colour or board column: `src/frontend/features/factory/states.ts`
- Change where waves appear on the board and how they are grouped: `src/frontend/features/factory/WaveTree.tsx`, `src/frontend/features/factory/waveTree.ts`
- Add a pane or an action to a task's screen: `src/frontend/features/factory/TaskView.tsx`
- Show a new kind of check, round trigger or event in a task's history: `src/frontend/features/factory/TaskTimeline.tsx`, `src/frontend/features/factory/useTaskTimeline.ts`
- Offer another choice when a task is started: `src/frontend/features/factory/NewTaskDialog.tsx`, `src/frontend/features/factory/useFactoryTasks.ts`
- Support another agent role in the floating agent window: `src/frontend/features/factory/AgentWindow.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`AgentPanel.tsx`](factory/AgentPanel.tsx.md)                       | Side panel of a factory task: what its coding agent did, and a box to send that agent a message |
| [`AgentWindow.tsx`](factory/AgentWindow.tsx.md)                     | Floating window that shows one factory agent: its overview, and on request its session transcripts |
| [`ChangelogView.tsx`](factory/ChangelogView.tsx.md)                 | Shows a repository's changelog: what each factory merge into its default branch changed, newest first. |
| [`ConfigDraft.tsx`](factory/ConfigDraft.tsx.md)                     | Editor for the generated factory.yaml of a repository that does not have one yet |
| [`FactoryBoard.tsx`](factory/FactoryBoard.tsx.md)                   | Board of a repository's factory tasks and waves in the columns Working, Merging and Finished |
| [`FactorySettingsDialog.tsx`](factory/FactorySettingsDialog.tsx.md) | Dialog that shows a repository's factory settings read-only and edits the user's list of factory models |
| [`FactorySurface.tsx`](factory/FactorySurface.tsx.md)               | The factory tab of a repository: shows its task board, or one task's screen when the tab names a task |
| [`LazyFactory.ts`](factory/LazyFactory.ts.md)                       | Loads the factory tab, the changelog and the agent window only when first shown, outside the start page's bundle |
| [`NewTaskDialog.tsx`](factory/NewTaskDialog.tsx.md)                 | Dialog that starts a single factory task from a title, a request, images and an optional model choice |
| [`PreviewPane.tsx`](factory/PreviewPane.tsx.md)                     | Pane that starts, stops and shows a running preview of the app as a factory task changed it |
| [`ReviewStep.tsx`](factory/ReviewStep.tsx.md)                       | One code review as a timeline row with its findings, plus the row styles the factory timelines share |
| [`TaskHandoff.tsx`](factory/TaskHandoff.tsx.md)                     | Pane with a coder's closing message on its task and the list of files it changed |
| [`TaskSession.tsx`](factory/TaskSession.tsx.md)                     | Read-only view of a factory agent's session, drawn like a normal chat thread |
| [`TaskTimeline.tsx`](factory/TaskTimeline.tsx.md)                   | Compact history of a factory task by round: messages, checks, reviews, merge and total cost |
| [`TaskView.tsx`](factory/TaskView.tsx.md)                           | Screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside |
| [`WaveOutcome.tsx`](factory/WaveOutcome.tsx.md)                     | What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range |
| [`WaveTree.tsx`](factory/WaveTree.tsx.md)                           | Nested containers of a board column: tracks and milestones around waves, waves around their done tasks |
| [`items.ts`](factory/items.ts.md)                                   | Defines how a workspace tab names a factory board or one of its tasks, and reads that name back |
| [`requestImages.tsx`](factory/requestImages.tsx.md)                 | Attaching images to a factory request or message: picking, pasting, listing and sending them |
| [`states.ts`](factory/states.ts.md)                                 | Decides how a factory task's state is worded, coloured and placed on the board |
| [`styles.ts`](factory/styles.ts.md)                                 | Shared styles for the fields and buttons of the factory screens, so controls keep one shape |
| [`taskBrief.ts`](factory/taskBrief.ts.md)                           | Writes a factory task up as readable text: its request, final message and what was said to and by its coder |
| [`taskReview.ts`](factory/taskReview.ts.md)                         | Collects a user's review comments on a factory task's diff and sends them to its coder as one message |
| [`usage.ts`](factory/usage.ts.md)                                   | Formats token counts and spend of factory tasks and waves for display |
| [`useFactoryRepos.ts`](factory/useFactoryRepos.ts.md)               | Finds the factory's registered repository for a folder, registering the folder first when needed |
| [`useFactoryTasks.ts`](factory/useFactoryTasks.ts.md)               | Live lists of the factory's tasks and waves per repository, and of task starts still on their way |
| [`useTaskDiff.ts`](factory/useTaskDiff.ts.md)                       | Loads the files a factory task has changed, uncommitted work included, ready for the diff view |
| [`useTaskSession.ts`](factory/useTaskSession.ts.md)                 | Loads a factory agent's session as a read-only transcript and keeps it current while the agent works |
| [`useTaskTimeline.ts`](factory/useTaskTimeline.ts.md)               | Loads a factory task's history piece by piece as it grows, and groups it into rounds |
| [`waveTree.ts`](factory/waveTree.ts.md)                             | Decides which board column a factory wave belongs to and nests waves by track and milestone |

## Entry points

- [`src/frontend/features/factory/FactorySurface.tsx`](factory/FactorySurface.tsx.md) — The factory tab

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
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAgentWindow`](factory/LazyFactory.ts.md#interface-LazyAgentWindow) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyChangelogView`](factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:19-22` |
| [`LazyFactorySurface`](factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |
| [`factoryItem`](factory/items.ts.md#interface-factoryItem) | function | ×1 | ×1 | Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given. | `src/frontend/features/factory/items.ts:7-9` |
| [`parseFactoryPath`](factory/items.ts.md#interface-parseFactoryPath) | function | ×1 | ×1 | Repo path and task a factory item's path names. | `src/frontend/features/factory/items.ts:12-15` |
| [`useFactoryRepos`](factory/useFactoryRepos.ts.md#interface-useFactoryRepos) | function | ×1 | ×1 | Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down. | `src/frontend/features/factory/useFactoryRepos.ts:16-29` |

**`LazyAgentWindow`** · `src/frontend/features/factory/LazyFactory.ts:14-17` · constant · ×1 files · ×1 uses

```ts
export const LazyAgentWindow
```

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:19-22` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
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
