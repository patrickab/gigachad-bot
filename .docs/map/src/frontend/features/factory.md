# `src/frontend/features/factory`

Desktop screens of the agent factory: start, follow, review and steer a repository's background coding tasks.

The agent factory runs coding agents in the background, checks their work and merges it. Here the user sees which work waits on them, reads what an agent did, comments on its changes, tries a preview of the result and chooses which models the factory may use and the big model of a new task; a repository's own settings come from its committed `factory.yaml`, and the factory refuses to save them from here. A task is one piece of coding work; a wave is a group of tasks reviewed and merged together.

A factory tab names a repository and optionally a task, and `FactorySurface.tsx` shows the board or that task's screen accordingly. Both take their data from `useFactoryTasks.ts`, which reads the task and wave lists through the frontend's shared factory reads: one read for all views asking the same, repeated when the backend reports a change, as soon as a view is visible, and after the user's own starts and commands. The task list holds the unfinished and recently finished tasks; the board reads the whole history once the user asks for all, and a task no list holds is asked by its id. The task screen adds the task's history and agent session, both polled while an agent works, the session only while its pane is shown; it reads the diff only while a pane showing its files is open, again when the history has grown. Messages and review comments go back to the factory as text for the coder. After a failed read the last known data stays on screen beside the error, and a refused start stays on the board as a card until it is retried or dismissed, or the page is reloaded.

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
| [`TaskView.tsx`](factory/TaskView.tsx.md)                           | Desktop screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside |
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
- [`src/frontend/features/mobile/factory/`](mobile/factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/navigation/`](navigation.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryTasks`](factory/useFactoryTasks.ts.md#interface-useFactoryTasks) | function | ×3 | ×3 | Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves. | `src/frontend/features/factory/useFactoryTasks.ts:40-54` |
| [`shownState`](factory/states.ts.md#interface-shownState) | function | ×2 | ×4 | The state the screens show for `task`. | `src/frontend/features/factory/states.ts:18-21` |
| [`taskStatusLine`](factory/states.ts.md#interface-taskStatusLine) | function | ×2 | ×2 | One-line status of a task: the shown state, and the round once the first one started. | `src/frontend/features/factory/states.ts:63-67` |
| [`taskTone`](factory/states.ts.md#interface-taskTone) | function | ×2 | ×2 | Tone of a task's dot: its state's, pulsing only while a runner holds the task. | `src/frontend/features/factory/states.ts:79-83` |
| [`waveName`](factory/waveTree.ts.md#interface-waveName) | function | ×2 | ×2 | The last segment of a wave's tag: its name on its tasks' cards. | `src/frontend/features/factory/waveTree.ts:44-46` |
| [`FINISHED_STATES`](factory/states.ts.md#interface-FINISHED_STATES) | constant | ×1 | ×2 | States of a finished task: its diff no longer moves. | `src/frontend/features/factory/states.ts:60` |
| [`LazyAgentWindow`](factory/LazyFactory.ts.md#interface-LazyAgentWindow) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:14-17` |
| [`LazyChangelogView`](factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:19-22` |
| [`LazyFactorySurface`](factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the board, task view and dialogs in the start page's… | `src/frontend/features/factory/LazyFactory.ts:9-12` |
| [`STATE_LABELS`](factory/states.ts.md#interface-STATE_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/states.ts:28-39` |
| [`WAITING_STATES`](factory/states.ts.md#interface-WAITING_STATES) | constant | ×1 | ×1 | States that wait on the supervisor or the user: the Waiting block at the top of Working. | `src/frontend/features/factory/states.ts:50` |
| [`factoryItem`](factory/items.ts.md#interface-factoryItem) | function | ×1 | ×1 | Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given. | `src/frontend/features/factory/items.ts:7-9` |
| [`knownState`](factory/states.ts.md#interface-knownState) | function | ×1 | ×1 | `state` itself when this frontend knows it, else `unknown`. | `src/frontend/features/factory/states.ts:24-26` |
| [`parseFactoryPath`](factory/items.ts.md#interface-parseFactoryPath) | function | ×1 | ×1 | Repo path and task a factory item's path names. | `src/frontend/features/factory/items.ts:12-15` |
| [`startTask`](factory/useFactoryTasks.ts.md#interface-startTask) | function | ×1 | ×1 | Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it… | `src/frontend/features/factory/useFactoryTasks.ts:175-178` |
| [`statusTone`](factory/states.ts.md#interface-statusTone) | function | ×1 | ×1 | Visual weight of a state: what is running, what waits on the user, what failed. | `src/frontend/features/factory/states.ts:70-76` |
| [`taskBrief`](factory/taskBrief.ts.md#interface-taskBrief) | function | ×1 | ×1 | `task` as markdown; `lastMessage` is the core's, shown as the final message once the task is finished. | `src/frontend/features/factory/taskBrief.ts:43-59` |
| [`taskRevision`](factory/states.ts.md#interface-taskRevision) | function | ×1 | ×1 | What moves when the task's session grows: its state, its runner and its usage. | `src/frontend/features/factory/states.ts:86-89` |
| [`useFactoryRepos`](factory/useFactoryRepos.ts.md#interface-useFactoryRepos) | function | ×1 | ×1 | Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down. | `src/frontend/features/factory/useFactoryRepos.ts:16-29` |
| [`useFactoryTask`](factory/useFactoryTasks.ts.md#interface-useFactoryTask) | function | ×1 | ×1 | The task `id` as the last read list has it, undefined until a view read one. | `src/frontend/features/factory/useFactoryTasks.ts:77-95` |
| [`useOlderTasks`](factory/useFactoryTasks.ts.md#interface-useOlderTasks) | function | ×1 | ×1 | The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the… | `src/frontend/features/factory/useFactoryTasks.ts:57-66` |
| [`useTaskDiff`](factory/useTaskDiff.ts.md#interface-useTaskDiff) | function | ×1 | ×1 | The files of task `taskId`'s diff, undefined until the first answer. | `src/frontend/features/factory/useTaskDiff.ts:14-40` |
| [`useTaskLastMessage`](factory/useFactoryTasks.ts.md#interface-useTaskLastMessage) | function | ×1 | ×1 | What the coder of task `id` said last, as the core's `tasks.get` answers it; null until read or while it has said… | `src/frontend/features/factory/useFactoryTasks.ts:130-148` |
| [`useTaskReview`](factory/taskReview.ts.md#interface-useTaskReview) | function | ×1 | ×1 | Pending review comments of task `taskId` on its diff `files`, shown as `state`. | `src/frontend/features/factory/taskReview.ts:23-44` |
| [`useTaskSession`](factory/useTaskSession.ts.md#interface-useTaskSession) | function | ×1 | ×1 | The transcript of the session `sessionId`, null until the first read. | `src/frontend/features/factory/useTaskSession.ts:65-75` |
| [`useTaskTimeline`](factory/useTaskTimeline.ts.md#interface-useTaskTimeline) | function | ×1 | ×1 | The timeline of task `taskId`, in append order. | `src/frontend/features/factory/useTaskTimeline.ts:126-142` |
| [`withImages`](factory/requestImages.tsx.md#interface-withImages) | function | ×1 | ×1 | `text` followed by the stored images' paths, one per line: the core takes text only, the coder opens the paths. | `src/frontend/features/factory/requestImages.tsx:9-11` |

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:40-54` · function · ×3 files · ×3 uses

```ts
export function useFactoryTasks(repo: string, { all = false }: { all?: boolean } = {}): { tasks: FactoryTask[]; waves: FactoryWave[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

Tasks of the repo at path `repo`, newest first (started here or from the CLI), and its waves.

- The unfinished and the recently finished tasks (the default window of `tasks.list`); with `all` its whole history
- Kept current by `useFactoryRead`, for every view of the repo together and only while one is visible
- Both lists stay empty until both were read (`isRead`), so no task of a wave shows outside it meanwhile
- A running task whose wave is not listed yet is left out until the wave list has it, or failed to be read
- `refresh` reads both again, for a change this page made itself
- A failed read keeps the last tasks and waves and sets `error`, the next successful one clears it

**`shownState`** · `src/frontend/features/factory/states.ts:18-21` · function · ×2 files · ×4 uses

```ts
export function shownState(task: Pick<FactoryTask, "state" | "interrupted">): FactoryShownState
```

The state the screens show for `task`.

- `starting`: its session has no factory state yet, shown as "Launching session" until the agent works
- `interrupted`: the core reports the task interrupted (no runner lives), also before its first factory state

**`taskStatusLine`** · `src/frontend/features/factory/states.ts:63-67` · function · ×2 files · ×2 uses

```ts
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round">): string
```

One-line status of a task: the shown state, and the round once the first one started.

**`taskTone`** · `src/frontend/features/factory/states.ts:79-83` · function · ×2 files · ×2 uses

```ts
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone
```

Tone of a task's dot: its state's, pulsing only while a runner holds the task.

**`waveName`** · `src/frontend/features/factory/waveTree.ts:44-46` · function · ×2 files · ×2 uses

```ts
export function waveName(wave: Pick<FactoryWave, "tag">): string
```

The last segment of a wave's tag: its name on its tasks' cards.

**`FINISHED_STATES`** · `src/frontend/features/factory/states.ts:60` · constant · ×1 files · ×2 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

States of a finished task: its diff no longer moves.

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

**`STATE_LABELS`** · `src/frontend/features/factory/states.ts:28-39` · constant · ×1 files · ×1 uses

```ts
export const STATE_LABELS: Record<FactoryShownState, string>
```

**`WAITING_STATES`** · `src/frontend/features/factory/states.ts:50` · constant · ×1 files · ×1 uses

```ts
export const WAITING_STATES: readonly FactoryShownState[]
```

States that wait on the supervisor or the user: the Waiting block at the top of Working.

**`factoryItem`** · `src/frontend/features/factory/items.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function factoryItem(repo: string, taskId?: string): WorkspaceItem
```

Workspace item that shows the factory board of the repo at path `repo`, or one of its tasks when `taskId` is given.

**`knownState`** · `src/frontend/features/factory/states.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function knownState(state: FactoryTaskState): FactoryShownState
```

`state` itself when this frontend knows it, else `unknown`.

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×1 files · ×1 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

Repo path and task a factory item's path names.

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:175-178` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Start a task and wait for the core to accept it; rejects with its refusal. The list holds the task afterwards, if it can be read.

**`statusTone`** · `src/frontend/features/factory/states.ts:70-76` · function · ×1 files · ×1 uses

```ts
export function statusTone(state: FactoryShownState): StatusTone
```

Visual weight of a state: what is running, what waits on the user, what failed.

**`taskBrief`** · `src/frontend/features/factory/taskBrief.ts:43-59` · function · ×1 files · ×1 uses

```ts
export function taskBrief(
  task: Pick<FactoryTask, "state" | "interrupted" | "question">,
  lastMessage: string | null,
  entries: readonly FactoryTimelineEntry[],
): string
```

`task` as markdown; `lastMessage` is the core's, shown as the final message once the task is finished.

**`taskRevision`** · `src/frontend/features/factory/states.ts:86-89` · function · ×1 files · ×1 uses

```ts
export function taskRevision(task: FactoryTask | undefined): string
```

What moves when the task's session grows: its state, its runner and its usage.

**`useFactoryRepos`** · `src/frontend/features/factory/useFactoryRepos.ts:16-29` · function · ×1 files · ×1 uses

```ts
export function useFactoryRepos(enabled: boolean): (directory: string) => Promise<string>
```

Paths of the repos registered with the factory, loaded once while `enabled`; empty while the backend is down.

**`useFactoryTask`** · `src/frontend/features/factory/useFactoryTasks.ts:77-95` · function · ×1 files · ×1 uses

```ts
export function useFactoryTask(id: string): FactoryTask | undefined
```

The task `id` as the last read list has it, undefined until a view read one.

- An older finished task is in no default list: once a list was read without it, the core's `tasks.get` answers it

**`useOlderTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:57-66` · function · ×1 files · ×1 uses

```ts
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> }
```

The finished tasks of `repo` that `current` (its default list) lacks, read only while `isWanted`; `isLoading` until the first answer.

**`useTaskDiff`** · `src/frontend/features/factory/useTaskDiff.ts:14-40` · function · ×1 files · ×1 uses

```ts
export function useTaskDiff(taskId: string, revision: number, started: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of task `taskId`'s diff, undefined until the first answer.

- Read on mount and again whenever `revision` changes, the shown files stay until the new ones arrive
- A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error

**`useTaskLastMessage`** · `src/frontend/features/factory/useFactoryTasks.ts:130-148` · function · ×1 files · ×1 uses

```ts
export function useTaskLastMessage(id: string, revision: string): { lastMessage: string | null; error: string }
```

What the coder of task `id` said last, as the core's `tasks.get` answers it; null until read or while it has said nothing.

- Read on mount and again whenever `revision` changes (the owner passes a value that moves with the task)
- `id` is fixed per mount: key the owner by task
- A failed read keeps the message and sets `error`, the next successful one clears it

**`useTaskReview`** · `src/frontend/features/factory/taskReview.ts:23-44` · function · ×1 files · ×1 uses

```ts
export function useTaskReview(taskId: string, state: FactoryShownState | undefined, canSend: boolean, files: BranchDiffFile[] | undefined)
```

Pending review comments of task `taskId` on its diff `files`, shown as `state`.

- Sendable while `canSend`: the core accepts `tasks.message` for the task
- A sent review clears the comments it sent, a failed one keeps them and reports the error
- Comments are discarded when the task finishes while it is shown, as its diff then no longer moves

**`useTaskSession`** · `src/frontend/features/factory/useTaskSession.ts:65-75` · function · ×1 files · ×1 uses

```ts
export function useTaskSession(sessionId: string, revision: string, running: boolean, isShown = true): { transcript: Transcript | null; error: string }
```

The transcript of the session `sessionId`, null until the first read.

- Read again whenever `revision` changes, so the read when a task stops still lands, and every `TIMELINE_POLL_MS` while `running`
- Nothing is read while the owner does not show it (`isShown`), and once when it is shown again
- The poll pauses while the page is hidden or the app tab is not in front, and reads once when either returns
- `sessionId` is empty until the task is known, then read at once; once known it is fixed per mount: key the owner by task
- A failed read keeps the transcript and sets `error`, the next successful one clears it

**`useTaskTimeline`** · `src/frontend/features/factory/useTaskTimeline.ts:126-142` · function · ×1 files · ×1 uses

```ts
export function useTaskTimeline(taskId: string, revision: string, running: boolean): { entries: FactoryTimelineEntry[]; error: string }
```

The timeline of task `taskId`, in append order.

- Reads all of it once, then on from the last answer's `next` whenever `revision` changes (the owner passes a value
  that moves with the task) and every `TIMELINE_POLL_MS` while `running` and no read is pending
  (paused while the page is hidden or the app tab is not in front, one read when either returns)
- Reads run one after another, so no entry arrives twice
- `taskId` is fixed per mount: key the owner by task
- A failed read keeps the entries and sets `error`, the next successful one clears it

**`withImages`** · `src/frontend/features/factory/requestImages.tsx:9-11` · function · ×1 files · ×1 uses

```tsx
export function withImages(text: string, paths: readonly string[]): string
```

`text` followed by the stored images' paths, one per line: the core takes text only, the coder opens the paths.
