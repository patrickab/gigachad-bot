# `src/frontend/features/factory`

Desktop screens of the agent factory: follow, review and steer a repository's background coding tasks and plans.

The agent factory runs coding agents in the background, checks their work and merges it; without these screens the user could not see what waits on them or step in. A task is one piece of coding work and a wave is a group of tasks reviewed and merged together: here the user follows both, starts a task, comments on its changes, tries a preview of its result, reads the repository's changelog and agent pages, and manages the factory's models and settings. `panel/` holds the factory's views of plans, open decisions and analytics, which the app shell, these screens and the coding-agent tab show.

A factory tab names a repository and optionally a task, and `FactorySurface.tsx` shows the board or that task's screen. Both read through `useFactoryTasks.ts`: lists of rows with only what a list shows, shared by all views and read again when the backend reports a change, and the detail of a task or wave once it is opened. The task screen adds the task's history, diff and agent session, and messages and review comments go back to the factory as text for the coder. Typed text is kept in browser storage: a new task's title and request until the factory accepted the task, unsent answers to brainstorm questions, and the unsent message to a coder, the latter shared with the phone's task screen; attached images outlive their view but not a reload (`requestImages.tsx`). After a failed read the last known data stays beside the error, and a refused task start stays on the board until it is retried, dismissed or the page is reloaded.

## Boundaries

- The app shell loads the board, changelog and agent page through `LazyFactory.ts`: a static import puts them in the start page's bundle (LazyFactory.ts)
- The coding-agent and shared thread features (`features/pi`, `features/threads`) may import `panel/` but nothing else of this directory (eslint.config.mjs), because the board and task screen import `features/pi` (panel/agentWindow.ts)
- The phone's factory screens reuse the state rules and task readers here and draw their own screens
- Whether a task can be messaged, retried or cancelled follows the actions the factory lists for it, not its state (TaskView.tsx, AgentPanel.tsx)

## Where to change

- Show a new task state, or change its colour or board column (its wording is in `lib/domain/factory.ts`): `src/frontend/features/factory/panel/taskLook.ts`, `src/frontend/features/factory/states.ts`
- Change where waves appear on the board and how they are grouped: `src/frontend/features/factory/WaveTree.tsx`, `src/frontend/features/factory/waveTree.ts`
- Add a pane or an action to a task's screen: `src/frontend/features/factory/TaskView.tsx`
- Show a new kind of check, round trigger or event in a task's history: `src/frontend/features/factory/TaskTimeline.tsx`, `src/frontend/features/factory/useTaskTimeline.ts`
- Offer another choice when a task is started: `src/frontend/features/factory/NewTaskDialog.tsx`, `src/frontend/features/factory/useFactoryTasks.ts`
- Support another agent role on the agent page, or change its report texts: `src/frontend/features/factory/AgentPage.tsx`, `src/frontend/features/factory/factoryDetail.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`panel/`](factory/panel.md)                                        | The agent factory's views in the app: plans and their progress, decisions awaiting the user, and analytics. |
| [`AgentPage.tsx`](factory/AgentPage.tsx.md)                         | The page of one factory agent: its overview, and on request the transcript of one of its sessions |
| [`AgentPanel.tsx`](factory/AgentPanel.tsx.md)                       | Side panel of a factory task: what its coding agent did, and a box to send that agent a message |
| [`ChangelogView.tsx`](factory/ChangelogView.tsx.md)                 | Shows a repository's changelog: what each factory merge into its default branch changed, newest first. |
| [`FactoryBoard.tsx`](factory/FactoryBoard.tsx.md)                   | Board of a repository's factory tasks and waves in the columns Working, Merging and Finished |
| [`FactorySettingsDialog.tsx`](factory/FactorySettingsDialog.tsx.md) | Dialog that shows a repository's factory settings read-only and edits the user's list of factory models |
| [`FactorySurface.tsx`](factory/FactorySurface.tsx.md)               | The factory tab of a repository: shows its task board, or one task's screen when the tab names a task |
| [`LazyFactory.ts`](factory/LazyFactory.ts.md)                       | Loads the factory tab, the changelog and the agent window only when first shown, outside the start page's bundle |
| [`NewTaskDialog.tsx`](factory/NewTaskDialog.tsx.md)                 | Dialog that starts a single factory task from a title, a request, images and an optional model |
| [`PreviewPane.tsx`](factory/PreviewPane.tsx.md)                     | Pane that starts, stops and shows a running preview of the app as a factory task changed it |
| [`ReviewStep.tsx`](factory/ReviewStep.tsx.md)                       | One code review as a timeline row with its findings, plus the row parts the factory timelines share |
| [`TaskHandoff.tsx`](factory/TaskHandoff.tsx.md)                     | Pane with a coder's closing message on its task and the list of files it changed |
| [`TaskSession.tsx`](factory/TaskSession.tsx.md)                     | Read-only view of a factory agent's session, drawn like a normal chat thread, or a message why it shows none |
| [`TaskTimeline.tsx`](factory/TaskTimeline.tsx.md)                   | Compact history of a factory task by round: messages, checks, reviews, merge and total cost |
| [`TaskView.tsx`](factory/TaskView.tsx.md)                           | Desktop screen of one factory task: session, brief, handoff, changes and preview, with its agent alongside |
| [`WaveOutcome.tsx`](factory/WaveOutcome.tsx.md)                     | What happened to a factory wave as a whole: its reviews, failed checks and the merged commit range |
| [`WaveTree.tsx`](factory/WaveTree.tsx.md)                           | Nested containers of a board column: tracks and milestones around waves, waves around their done tasks |
| [`factoryDetail.ts`](factory/factoryDetail.ts.md)                   | Writes the markdown overviews that the agent windows show for orchestrators, reviewers, scouts and plans |
| [`items.ts`](factory/items.ts.md)                                   | Defines how a workspace tab names a factory board or one of its tasks, and reads that name back |
| [`requestImages.tsx`](factory/requestImages.tsx.md)                 | Attaching images to a factory request or message: picking, pasting, listing and sending them |
| [`snapAgentView.tsx`](factory/snapAgentView.tsx.md)                 | Opens a factory agent's page as a view beside the tab in front |
| [`states.ts`](factory/states.ts.md)                                 | Gives the factory screens a task's status line, dot colour and board column, and tells when its details moved |
| [`taskBrief.ts`](factory/taskBrief.ts.md)                           | Writes a factory task up as readable text: its request, final message and what was said to and by its coder |
| [`taskReview.ts`](factory/taskReview.ts.md)                         | Holds a factory task's diff and the user's review comments on it, and sends them to its coder as one message |
| [`usage.ts`](factory/usage.ts.md)                                   | Writes the token and spend lines of factory tasks and waves |
| [`useFactoryRepos.ts`](factory/useFactoryRepos.ts.md)               | Finds the factory's registered repository for a folder, registering the folder first when needed |
| [`useFactoryTasks.ts`](factory/useFactoryTasks.ts.md)               | Live lists of the factory's tasks and waves, the details of an opened one, and task starts still on their way |
| [`useTaskSession.ts`](factory/useTaskSession.ts.md)                 | Loads a factory agent's session as a read-only transcript and keeps it current while the agent works |
| [`useTaskTimeline.ts`](factory/useTaskTimeline.ts.md)               | Loads a factory task's history piece by piece as it grows, and groups it into rounds |
| [`waveTree.ts`](factory/waveTree.ts.md)                             | Decides which board column a factory wave belongs to and nests waves by track and milestone. |

## Entry points

- [`src/frontend/features/factory/FactorySurface.tsx`](factory/FactorySurface.tsx.md) — The factory tab

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/editor/diff/`](editor/diff.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/mobile/factory/`](mobile/factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/factory/`](pi/factory.md)
- [`src/frontend/features/pi/repo-map/`](pi/repo-map.md)
- [`src/frontend/features/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isWaveFinal`](factory/panel/waveTone.ts.md#interface-isWaveFinal) | constant | ×3 | ×6 |  | `src/frontend/features/factory/panel/waveTone.ts:5` |
| [`isWaveFinal`](factory/panel/waveTone.ts.md#interface-isWaveFinal) | re-export | ×3 | ×6 | from src/frontend/features/factory/panel/waveTone.ts | `src/frontend/features/factory/states.ts:63` |
| [`useFactoryTasks`](factory/useFactoryTasks.ts.md#interface-useFactoryTasks) | function | ×3 | ×3 | The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing. | `src/frontend/features/factory/useFactoryTasks.ts:32-46` |
| [`AgentWindowContext`](factory/panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |
| [`FactorySetupDialog`](factory/panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |
| [`factoryItem`](factory/items.ts.md#interface-factoryItem) | function | ×2 | ×2 | The item of the board of the repo at path `repo`, with `taskId` of one of its tasks. | `src/frontend/features/factory/items.ts:8-10` |
| [`openAgent`](factory/snapAgentView.tsx.md#interface-openAgent) | function | ×2 | ×2 | Shows the agent `handle` beside the tab in front. | `src/frontend/features/factory/snapAgentView.tsx:27-29` |
| [`taskStatusLine`](factory/states.ts.md#interface-taskStatusLine) | function | ×2 | ×2 | The shown state, the round once the first one started, and until when the task waits for a rate limit. | `src/frontend/features/factory/states.ts:27-33` |
| [`taskTone`](factory/states.ts.md#interface-taskTone) | function | ×2 | ×2 | Tone of a task's dot: its state's, pulsing only while a runner holds the task. | `src/frontend/features/factory/states.ts:44-48` |
| [`useAgentWindow`](factory/panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×2 | ×2 | Null where there is no place to open an agent's page, as on the phone. | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`waveName`](factory/waveTree.ts.md#interface-waveName) | function | ×2 | ×2 | The last segment of the wave's tag. | `src/frontend/features/factory/waveTree.ts:31-33` |
| [`waveTone`](factory/panel/waveTone.ts.md#interface-waveTone) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/waveTone.ts:7-12` |
| [`waveTone`](factory/panel/waveTone.ts.md#interface-waveTone) | re-export | ×2 | ×2 | from src/frontend/features/factory/panel/waveTone.ts | `src/frontend/features/factory/states.ts:63` |
| [`AGENT_VIEW`](factory/panel/agentWindow.ts.md#interface-AGENT_VIEW) | constant | ×1 | ×2 | The kind under which an agent's page is known to the snap views. | `src/frontend/features/factory/panel/agentWindow.ts:7` |
| [`FINISHED_STATES`](factory/panel/taskLook.ts.md#interface-FINISHED_STATES) | constant | ×1 | ×2 |  | `src/frontend/features/factory/panel/taskLook.ts:16` |
| [`FINISHED_STATES`](factory/panel/taskLook.ts.md#interface-FINISHED_STATES) | re-export | ×1 | ×2 | from src/frontend/features/factory/panel/taskLook.ts | `src/frontend/features/factory/states.ts:62` |
| [`FactoryDocs`](factory/panel/FactoryDocs.tsx.md#interface-FactoryDocs) | function | ×1 | ×1 | `onOpenPart` gets the role whose view holds the part. | `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` |
| [`FactoryGraphPage`](factory/panel/FactoryGraphPage.tsx.md#interface-FactoryGraphPage) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:24-64` |
| [`FactoryItemPage`](factory/panel/FactoryItemPage.tsx.md#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:28-91` |
| [`FactorySidebar`](factory/panel/FactorySidebar.tsx.md#interface-FactorySidebar) | function | ×1 | ×2 | The tree of the brainstorm's repository, read only while `isShown`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:60-95` |
| [`FactoryViewOf`](factory/panel/usePlanPages.ts.md#interface-FactoryViewOf) | type | ×1 | ×1 | What the factory view was opened for: its plans show in full at first, a session's own ones alone. | `src/frontend/features/factory/panel/usePlanPages.ts:22` |
| [`LazyChangelogView`](factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:16-19` |
| [`LazyFactorySurface`](factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:6-9` |
| [`PlanDiscussion`](factory/panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×2 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:34-38` |
| [`SessionFactory`](factory/panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×6 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` |
| [`WAITING_STATES`](factory/states.ts.md#interface-WAITING_STATES) | constant | ×1 | ×1 | States that wait on the supervisor or the user. | `src/frontend/features/factory/states.ts:17` |
| [`WaveAnalytics`](factory/panel/WaveAnalytics.tsx.md#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:55-85` |
| [`knownState`](factory/panel/taskLook.ts.md#interface-knownState) | function | ×1 | ×1 | `unknown` for a state this frontend does not know. | `src/frontend/features/factory/panel/taskLook.ts:12-14` |
| [`knownState`](factory/panel/taskLook.ts.md#interface-knownState) | re-export | ×1 | ×1 | from src/frontend/features/factory/panel/taskLook.ts | `src/frontend/features/factory/states.ts:62` |
| [`parseFactoryPath`](factory/items.ts.md#interface-parseFactoryPath) | function | ×1 | ×3 |  | `src/frontend/features/factory/items.ts:12-15` |
| [`sessionPlaceholder`](factory/useTaskSession.ts.md#interface-sessionPlaceholder) | function | ×1 | ×1 | What stands in the place of the transcript, null when there are messages to draw. | `src/frontend/features/factory/useTaskSession.ts:22-26` |
| [`shownState`](factory/panel/taskLook.ts.md#interface-shownState) | function | ×1 | ×3 | The state the screens show for `task`: `interrupted` before any other, `starting` until it has one. | `src/frontend/features/factory/panel/taskLook.ts:6-9` |
| [`shownState`](factory/panel/taskLook.ts.md#interface-shownState) | re-export | ×1 | ×3 | from src/frontend/features/factory/panel/taskLook.ts | `src/frontend/features/factory/states.ts:62` |
| [`startTask`](factory/useFactoryTasks.ts.md#interface-startTask) | function | ×1 | ×1 | Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal. | `src/frontend/features/factory/useFactoryTasks.ts:167-170` |
| [`statusTone`](factory/states.ts.md#interface-statusTone) | function | ×1 | ×1 |  | `src/frontend/features/factory/states.ts:35-41` |
| [`taskBrief`](factory/taskBrief.ts.md#interface-taskBrief) | function | ×1 | ×1 | `lastMessage` shows as the final message once the task is finished. | `src/frontend/features/factory/taskBrief.ts:7-14` |
| [`useFactoryRepos`](factory/useFactoryRepos.ts.md#interface-useFactoryRepos) | function | ×1 | ×1 | Answers the registered repo at a directory; registers its checkout first when the factory does not know it yet. | `src/frontend/features/factory/useFactoryRepos.ts:13-25` |
| [`useOlderTasks`](factory/useFactoryTasks.ts.md#interface-useOlderTasks) | function | ×1 | ×1 | The finished tasks of `repo` that `current` lacks, read only while `isWanted`: the factory then looks at every task… | `src/frontend/features/factory/useFactoryTasks.ts:49-58` |
| [`useOpenedTask`](factory/useFactoryTasks.ts.md#interface-useOpenedTask) | function | ×1 | ×1 | The opened task `id`: `task` is its row in a list already read, at once, `detail` the whole task once read. A task no… | `src/frontend/features/factory/useFactoryTasks.ts:136-140` |
| [`useSessionWaves`](factory/panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi… | `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` |
| [`useSetupQuestion`](factory/panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` |
| [`useTaskReview`](factory/taskReview.ts.md#interface-useTaskReview) | function | ×1 | ×1 | The diff of task `taskId` and the pending review comments on it, which are kept across reloads. | `src/frontend/features/factory/taskReview.ts:22-53` |
| [`useTaskSession`](factory/useTaskSession.ts.md#interface-useTaskSession) | function | ×1 | ×1 | The transcript of the session `sessionId`, empty while that is not known yet. | `src/frontend/features/factory/useTaskSession.ts:73-88` |
| [`useTaskTimeline`](factory/useTaskTimeline.ts.md#interface-useTaskTimeline) | function | ×1 | ×1 | The timeline of task `taskId`, in append order; key the owner by the task. | `src/frontend/features/factory/useTaskTimeline.ts:79-101` |
| [`useWaveDetail`](factory/useFactoryTasks.ts.md#interface-useWaveDetail) | function | ×1 | ×1 | The whole wave `id`; `wave` is its row, undefined until listed. | `src/frontend/features/factory/useFactoryTasks.ts:143-145` |
| [`withImages`](factory/requestImages.tsx.md#interface-withImages) | function | ×1 | ×1 | `text` followed by the stored images' paths: the factory takes text only, the coder opens the paths. | `src/frontend/features/factory/requestImages.tsx:22-24` |

**`isWaveFinal`** · `src/frontend/features/factory/panel/waveTone.ts:5` · constant · ×3 files · ×6 uses

```ts
export const isWaveFinal
```

**`isWaveFinal`** · `src/frontend/features/factory/states.ts:63` · re-export · ×3 files · ×6 uses

Defined in [`src/frontend/features/factory/panel/waveTone.ts`](factory/panel/waveTone.ts.md#interface-isWaveFinal)

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:32-46` · function · ×3 files · ×3 uses

```ts
export function useFactoryTasks(repo: string | null): { tasks: FactoryTask[]; waves: FactoryWaveRow[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing.

- Both lists stay empty until both were read, and a running task is left out while the wave it names is not listed yet
- Kept current while a view of the repo is visible; `refresh` reads again after a change this page made
- A failed read keeps the last tasks and waves

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:12` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```

**`FactorySetupDialog`** · `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` · function · ×2 files · ×2 uses

```tsx
export function FactorySetupDialog({ repo, open, onClose, onSaved, dismiss }: FactorySetupDialogProps)
```

**`factoryItem`** · `src/frontend/features/factory/items.ts:8-10` · function · ×2 files · ×2 uses

```ts
export function factoryItem(repo: string, taskId?: string): WorkspaceItem
```

The item of the board of the repo at path `repo`, with `taskId` of one of its tasks.

**`openAgent`** · `src/frontend/features/factory/snapAgentView.tsx:27-29` · function · ×2 files · ×2 uses

```tsx
export function openAgent(handle: string)
```

Shows the agent `handle` beside the tab in front.

**`taskStatusLine`** · `src/frontend/features/factory/states.ts:27-33` · function · ×2 files · ×2 uses

```ts
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round"> & Partial<Pick<FactoryTask, "reason">>): string
```

The shown state, the round once the first one started, and until when the task waits for a rate limit.

**`taskTone`** · `src/frontend/features/factory/states.ts:44-48` · function · ×2 files · ×2 uses

```ts
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone
```

Tone of a task's dot: its state's, pulsing only while a runner holds the task.

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

Null where there is no place to open an agent's page, as on the phone.

**`waveName`** · `src/frontend/features/factory/waveTree.ts:31-33` · function · ×2 files · ×2 uses

```ts
export function waveName(wave: Pick<FactoryWaveRow, "tag">): string
```

The last segment of the wave's tag.

**`waveTone`** · `src/frontend/features/factory/panel/waveTone.ts:7-12` · function · ×2 files · ×2 uses

```ts
export function waveTone(wave: FactoryWaveRow): StatusTone
```

**`waveTone`** · `src/frontend/features/factory/states.ts:63` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/factory/panel/waveTone.ts`](factory/panel/waveTone.ts.md#interface-waveTone)

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:7` · constant · ×1 files · ×2 uses

```ts
export const AGENT_VIEW
```

The kind under which an agent's page is known to the snap views.

**`FINISHED_STATES`** · `src/frontend/features/factory/panel/taskLook.ts:16` · constant · ×1 files · ×2 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

**`FINISHED_STATES`** · `src/frontend/features/factory/states.ts:62` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/features/factory/panel/taskLook.ts`](factory/panel/taskLook.ts.md#interface-FINISHED_STATES)

**`FactoryDocs`** · `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo, shownPart, onOpenPart }: { repo: string; shownPart: string | null; onOpenPart: (role: MapViewRole, name: string) => void })
```

`onOpenPart` gets the role whose view holds the part.

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:24-64` · function · ×1 files · ×2 uses

```tsx
export function FactoryGraphPage({ brainstormRef, viewOf, origin, ownIds, openItemId, isShown, onOpenItem }: {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  origin: string | null
  /** The ids the session owns records as; null for one without plans or waves. */
  ownIds: ReadonlySet<string> | null
  /** The entry whose page is open. */
  openItemId: string | null
  isShown: boolean
  onOpenItem: (id: string, title: string) => void
}): ReactNode
```

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:28-91` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, isShown, discussion, onOpenItem }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, goal, wave or task. */
  itemId: string
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (id: string, title: string) => void
})
```

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:60-95` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, viewOf, ownIds, origin, isShown, error = null, planHere, onOpenAnalytics, ...items }: FactoryListProps & {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  /** The ids the session owns records and tasks as; null for one without plans or waves, which gets no Local. */
  ownIds: ReadonlySet<string> | null
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  onOpenAnalytics: () => void
})
```

The tree of the brainstorm's repository, read only while `isShown`.

**`FactoryViewOf`** · `src/frontend/features/factory/panel/usePlanPages.ts:22` · type · ×1 files · ×1 uses

```ts
export type FactoryViewOf
```

What the factory view was opened for: its plans show in full at first, a session's own ones alone.

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
```

**`LazyFactorySurface`** · `src/frontend/features/factory/LazyFactory.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyFactorySurface
```

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:34-38` · interface · ×1 files · ×2 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` · interface · ×1 files · ×6 uses

```ts
export interface SessionFactory
```

**`WAITING_STATES`** · `src/frontend/features/factory/states.ts:17` · constant · ×1 files · ×1 uses

```ts
export const WAITING_STATES: readonly FactoryShownState[]
```

States that wait on the supervisor or the user.

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:55-85` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```

**`knownState`** · `src/frontend/features/factory/panel/taskLook.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function knownState(state: string): FactoryShownState
```

`unknown` for a state this frontend does not know.

**`knownState`** · `src/frontend/features/factory/states.ts:62` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/factory/panel/taskLook.ts`](factory/panel/taskLook.ts.md#interface-knownState)

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×1 files · ×3 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

**`sessionPlaceholder`** · `src/frontend/features/factory/useTaskSession.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function sessionPlaceholder({ transcript, error }: TaskSessionRead): string | null
```

What stands in the place of the transcript, null when there are messages to draw.

**`shownState`** · `src/frontend/features/factory/panel/taskLook.ts:6-9` · function · ×1 files · ×3 uses

```ts
export function shownState(task: { state: string | null; interrupted: boolean }): FactoryShownState
```

The state the screens show for `task`: `interrupted` before any other, `starting` until it has one.

**`shownState`** · `src/frontend/features/factory/states.ts:62` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/features/factory/panel/taskLook.ts`](factory/panel/taskLook.ts.md#interface-shownState)

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:167-170` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal.

**`statusTone`** · `src/frontend/features/factory/states.ts:35-41` · function · ×1 files · ×1 uses

```ts
export function statusTone(state: FactoryShownState): StatusTone
```

**`taskBrief`** · `src/frontend/features/factory/taskBrief.ts:7-14` · function · ×1 files · ×1 uses

```ts
export function taskBrief(
  task: Pick<FactoryTask, "state" | "interrupted" | "question">,
  lastMessage: string | null,
  entries: readonly FactoryTimelineEntry[],
): string
```

`lastMessage` shows as the final message once the task is finished.

**`useFactoryRepos`** · `src/frontend/features/factory/useFactoryRepos.ts:13-25` · function · ×1 files · ×1 uses

```ts
export function useFactoryRepos(enabled: boolean): (directory: string) => Promise<string>
```

Answers the registered repo at a directory; registers its checkout first when the factory does not know it yet.

**`useOlderTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:49-58` · function · ×1 files · ×1 uses

```ts
export function useOlderTasks(repo: string, current: FactoryTask[], isWanted: boolean): { olderTasks: FactoryTask[]; isLoading: boolean; error: string | null; refresh: () => Promise<void> }
```

The finished tasks of `repo` that `current` lacks, read only while `isWanted`: the factory then looks at every task there ever was.

**`useOpenedTask`** · `src/frontend/features/factory/useFactoryTasks.ts:136-140` · function · ×1 files · ×1 uses

```ts
export function useOpenedTask(id: string): { task: FactoryTask | undefined; detail: FactoryTaskDetail | undefined; error: string | null }
```

The opened task `id`: `task` is its row in a list already read, at once, `detail` the whole task once read. A task no list
holds is its detail. `task` stays current only while the caller keeps its list read (`useFactoryTasks`).

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi session, reads nothing.

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-38` · function · ×1 files · ×1 uses

```ts
export function useSetupQuestion(repo: string)
```

**`useTaskReview`** · `src/frontend/features/factory/taskReview.ts:22-53` · function · ×1 files · ×1 uses

```ts
export function useTaskReview(taskId: string, task: FactoryTask | undefined, revision: number, isDiffPaneShown: boolean, refresh: () => Promise<void>)
```

The diff of task `taskId` and the pending review comments on it, which are kept across reloads.

- The diff is read while `isDiffPaneShown` or comments are pending, again whenever `revision` changes
- A sent review clears its comments and calls `refresh`, a failed one keeps them
- A task that finishes while it is shown discards its comments

**`useTaskSession`** · `src/frontend/features/factory/useTaskSession.ts:73-88` · function · ×1 files · ×1 uses

```ts
export function useTaskSession(sessionId: string, running: boolean, isShown = true): TaskSessionRead
```

The transcript of the session `sessionId`, empty while that is not known yet.

- Read only while `isShown`, the page is visible and the app tab is in front: at once when that begins, then on each news of the session
- A new `sessionId` starts without a transcript, a failed read keeps the one held

**`useTaskTimeline`** · `src/frontend/features/factory/useTaskTimeline.ts:79-101` · function · ×1 files · ×1 uses

```ts
export function useTaskTimeline(taskId: string, sessionId: string, running: boolean): { entries: FactoryTimelineEntry[]; error: string }
```

The timeline of task `taskId`, in append order; key the owner by the task.

- Read again on each news of the task's session, while the page is visible and the app tab in front
- `sessionId` may be empty while it is not known yet
- A failed read keeps the entries

**`useWaveDetail`** · `src/frontend/features/factory/useFactoryTasks.ts:143-145` · function · ×1 files · ×1 uses

```ts
export function useWaveDetail(id: string, wave: FactoryWaveRow | undefined): { detail: FactoryWaveDetail | undefined; error: string | null }
```

The whole wave `id`; `wave` is its row, undefined until listed.

**`withImages`** · `src/frontend/features/factory/requestImages.tsx:22-24` · function · ×1 files · ×1 uses

```tsx
export function withImages(text: string, paths: readonly string[]): string
```

`text` followed by the stored images' paths: the factory takes text only, the coder opens the paths.
