# `src/frontend/features/factory`

Desktop screens of the agent factory: follow, review and steer a repository's background coding tasks and plans.

The agent factory runs coding agents in the background, checks their work and merges it; without these screens the user could not see what waits on them or step in. A task is one piece of coding work and a wave is a group of tasks reviewed and merged together: here the user follows both, starts a task, comments on its changes, tries a preview of its result, reads the repository's changelog and agent pages, and manages the factory's models and settings. `panel/` holds the factory's views of plans, open decisions and analytics, which the app shell, these screens and the coding-agent tab show.

A factory tab names a repository and optionally a task, and `FactorySurface.tsx` shows the board or that task's screen. Both read through `useFactoryTasks.ts`: lists of rows with only what a list shows, shared by all views and read again when the backend reports a change, and the detail of a task or wave once it is opened. The task screen adds the task's history, diff and agent session, and messages and review comments go back to the factory as text for the coder. After a failed read the last known data stays beside the error, and a refused task start stays on the board until it is retried, dismissed or the page is reloaded.

## Boundaries

- The app shell loads the board, changelog and agent page through `LazyFactory.ts`: a static import puts them in the start page's bundle (LazyFactory.ts)
- The coding-agent feature (`features/pi`) may import `panel/` but nothing else of this directory, because the board and task screen import `features/pi` (panel/agentWindow.ts)
- The phone's factory screens reuse the state rules and task readers here and draw their own screens
- Whether a task can be messaged, retried or cancelled follows the actions the factory lists for it, not its state (TaskView.tsx, AgentPanel.tsx)

## Where to change

- Show a new task state, or change its colour or board column (its wording is in `lib/domain/factory.ts`): `src/frontend/features/factory/states.ts`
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
| [`states.ts`](factory/states.ts.md)                                 | Decides which state a factory task shows, its colour and its column on the board |
| [`taskBrief.ts`](factory/taskBrief.ts.md)                           | Writes a factory task up as readable text: its request, final message and what was said to and by its coder |
| [`taskReview.ts`](factory/taskReview.ts.md)                         | Holds a factory task's diff and the user's review comments on it, and sends them to its coder as one message |
| [`usage.ts`](factory/usage.ts.md)                                   | Writes the token and spend lines of factory tasks and waves |
| [`useFactoryRepos.ts`](factory/useFactoryRepos.ts.md)               | Finds the factory's registered repository for a folder, registering the folder first when needed |
| [`useFactoryTasks.ts`](factory/useFactoryTasks.ts.md)               | Live lists of the factory's tasks and waves, the details of an opened one, and task starts still on their way |
| [`useTaskSession.ts`](factory/useTaskSession.ts.md)                 | Loads a factory agent's session as a read-only transcript and keeps it current while the agent works |
| [`useTaskTimeline.ts`](factory/useTaskTimeline.ts.md)               | Loads a factory task's history piece by piece as it grows, and groups it into rounds |
| [`waveTree.ts`](factory/waveTree.ts.md)                             | Decides which board column a factory wave belongs to and nests waves by track and milestone |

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
- [`src/frontend/features/pi/session-page/`](pi/session-page.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isWaveFinal`](factory/panel/waveTone.ts.md#interface-isWaveFinal) | constant | ×5 | ×8 |  | `src/frontend/features/factory/panel/waveTone.ts:5` |
| [`DocumentTarget`](factory/panel/brainstormDocument.ts.md#interface-DocumentTarget) | interface | ×4 | ×5 | `documentId` is the id of a card, or of a wave or task, which has no document. | `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` |
| [`OVERVIEW_TAB`](factory/panel/brainstormDocument.ts.md#interface-OVERVIEW_TAB) | constant | ×4 | ×7 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:5` |
| [`DocumentTab`](factory/panel/brainstormDocument.ts.md#interface-DocumentTab) | type | ×3 | ×4 | OVERVIEW_TAB or a specification's record id. | `src/frontend/features/factory/panel/brainstormDocument.ts:7` |
| [`DocumentView`](factory/panel/brainstormDocument.ts.md#interface-DocumentView) | type | ×3 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:15` |
| [`PlanCard`](factory/panel/brainstormOverview.ts.md#interface-PlanCard) | interface | ×3 | ×6 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:78-102` |
| [`isWaveFinal`](factory/panel/waveTone.ts.md#interface-isWaveFinal) | re-export | ×3 | ×6 | from src/frontend/features/factory/panel/waveTone.ts | `src/frontend/features/factory/states.ts:74` |
| [`parseFactoryPath`](factory/items.ts.md#interface-parseFactoryPath) | function | ×3 | ×3 |  | `src/frontend/features/factory/items.ts:12-15` |
| [`useAgentWindow`](factory/panel/agentWindow.ts.md#interface-useAgentWindow) | function | ×3 | ×3 | Null where there is no place to open an agent's page, as on the phone. | `src/frontend/features/factory/panel/agentWindow.ts:15-17` |
| [`useFactoryTasks`](factory/useFactoryTasks.ts.md#interface-useFactoryTasks) | function | ×3 | ×3 | The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing. | `src/frontend/features/factory/useFactoryTasks.ts:32-46` |
| [`waveTone`](factory/panel/waveTone.ts.md#interface-waveTone) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/waveTone.ts:7-12` |
| [`AgentWindowContext`](factory/panel/agentWindow.ts.md#interface-AgentWindowContext) | constant | ×2 | ×4 |  | `src/frontend/features/factory/panel/agentWindow.ts:12` |
| [`ConventionalTitle`](factory/panel/PlanTree.tsx.md#interface-ConventionalTitle) | function | ×2 | ×2 | A conventional commit title with its scope, else its type, as a tag. | `src/frontend/features/factory/panel/PlanTree.tsx:343-351` |
| [`FactoryGraphPage`](factory/panel/FactoryGraphPage.tsx.md#interface-FactoryGraphPage) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/FactoryGraphPage.tsx:18-51` |
| [`FactorySetupDialog`](factory/panel/setup/FactorySetupDialog.tsx.md#interface-FactorySetupDialog) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx:18-26` |
| [`factoryItem`](factory/items.ts.md#interface-factoryItem) | function | ×2 | ×2 | The item of the board of the repo at path `repo`, with `taskId` of one of its tasks. | `src/frontend/features/factory/items.ts:8-10` |
| [`openAgent`](factory/snapAgentView.tsx.md#interface-openAgent) | function | ×2 | ×2 | Shows the agent `handle` beside the tab in front. | `src/frontend/features/factory/snapAgentView.tsx:27-29` |
| [`taskStatusLine`](factory/states.ts.md#interface-taskStatusLine) | function | ×2 | ×2 | The shown state, the round once the first one started, and until when the task waits for a rate limit. | `src/frontend/features/factory/states.ts:38-44` |
| [`taskTone`](factory/states.ts.md#interface-taskTone) | function | ×2 | ×2 | Tone of a task's dot: its state's, pulsing only while a runner holds the task. | `src/frontend/features/factory/states.ts:56-60` |
| [`waveName`](factory/waveTree.ts.md#interface-waveName) | function | ×2 | ×2 | The last segment of the wave's tag. | `src/frontend/features/factory/waveTree.ts:38-40` |
| [`waveTone`](factory/panel/waveTone.ts.md#interface-waveTone) | re-export | ×2 | ×2 | from src/frontend/features/factory/panel/waveTone.ts | `src/frontend/features/factory/states.ts:74` |
| [`AGENT_VIEW`](factory/panel/agentWindow.ts.md#interface-AGENT_VIEW) | constant | ×1 | ×2 | The kind under which an agent's page is known to the snap views. | `src/frontend/features/factory/panel/agentWindow.ts:7` |
| [`AgentLine`](factory/panel/AgentLine.tsx.md#interface-AgentLine) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/AgentLine.tsx:25-38` |
| [`BrainstormData`](factory/panel/useBrainstorm.ts.md#interface-BrainstormData) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/useBrainstorm.ts:14-32` |
| [`FINISHED_STATES`](factory/states.ts.md#interface-FINISHED_STATES) | constant | ×1 | ×2 |  | `src/frontend/features/factory/states.ts:35` |
| [`FactoryDocs`](factory/panel/FactoryDocs.tsx.md#interface-FactoryDocs) | function | ×1 | ×1 | `onOpenPart` gets the role whose view holds the part. | `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` |
| [`FactoryItemPage`](factory/panel/FactoryItemPage.tsx.md#interface-FactoryItemPage) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/FactoryItemPage.tsx:44-146` |
| [`FactorySidebar`](factory/panel/FactorySidebar.tsx.md#interface-FactorySidebar) | function | ×1 | ×2 | The factory overview of the brainstorm's repository, read only while `isShown`. | `src/frontend/features/factory/panel/FactorySidebar.tsx:103-145` |
| [`LazyChangelogView`](factory/LazyFactory.ts.md#interface-LazyChangelogView) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:16-19` |
| [`LazyFactorySurface`](factory/LazyFactory.ts.md#interface-LazyFactorySurface) | constant | ×1 | ×1 |  | `src/frontend/features/factory/LazyFactory.ts:6-9` |
| [`OpenAgentWindow`](factory/panel/agentWindow.ts.md#interface-OpenAgentWindow) | type | ×1 | ×1 | Takes the factory's handle of the agent: `coder:&lt;taskId>`, `orchestrator:&lt;waveId>`, ... | `src/frontend/features/factory/panel/agentWindow.ts:10` |
| [`OverviewActions`](factory/panel/BrainstormCards.tsx.md#interface-OverviewActions) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:33-41` |
| [`OverviewCard`](factory/panel/brainstormOverview.ts.md#interface-OverviewCard) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:103` |
| [`PlanDiscussion`](factory/panel/BrainstormDocument.tsx.md#interface-PlanDiscussion) | interface | ×1 | ×2 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` |
| [`RefusalNotice`](factory/panel/BrainstormCards.tsx.md#interface-RefusalNotice) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/BrainstormCards.tsx:403-410` |
| [`SessionFactory`](factory/panel/useSessionWaves.ts.md#interface-SessionFactory) | interface | ×1 | ×5 |  | `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` |
| [`SlimTreeContext`](factory/panel/PlanTree.tsx.md#interface-SlimTreeContext) | constant | ×1 | ×2 | Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. | `src/frontend/features/factory/panel/PlanTree.tsx:52` |
| [`SpecificationDetails`](factory/panel/BrainstormDocument.tsx.md#interface-SpecificationDetails) | function | ×1 | ×1 | What a specification asks for and the work on it, its texts edited in place. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:181-193` |
| [`SpecificationLine`](factory/panel/brainstormOverview.ts.md#interface-SpecificationLine) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:37-47` |
| [`WAITING_STATES`](factory/states.ts.md#interface-WAITING_STATES) | constant | ×1 | ×1 | States that wait on the supervisor or the user. | `src/frontend/features/factory/states.ts:26` |
| [`WaveAnalytics`](factory/panel/WaveAnalytics.tsx.md#interface-WaveAnalytics) | function | ×1 | ×2 |  | `src/frontend/features/factory/panel/WaveAnalytics.tsx:58-88` |
| [`isOwnedBy`](factory/panel/brainstormOverview.ts.md#interface-isOwnedBy) | constant | ×1 | ×1 | Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. | `src/frontend/features/factory/panel/brainstormOverview.ts:106-107` |
| [`knownState`](factory/states.ts.md#interface-knownState) | function | ×1 | ×1 | `unknown` for a state this frontend does not know. | `src/frontend/features/factory/states.ts:13-15` |
| [`sessionPlaceholder`](factory/useTaskSession.ts.md#interface-sessionPlaceholder) | function | ×1 | ×1 | What stands in the place of the transcript, null when there are messages to draw. | `src/frontend/features/factory/useTaskSession.ts:22-26` |
| [`shownState`](factory/states.ts.md#interface-shownState) | function | ×1 | ×3 | The state the screens show for `task`: `interrupted` before any other, `starting` until it has one. | `src/frontend/features/factory/states.ts:7-10` |
| [`startTask`](factory/useFactoryTasks.ts.md#interface-startTask) | function | ×1 | ×1 | Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal. | `src/frontend/features/factory/useFactoryTasks.ts:166-169` |
| [`statusTone`](factory/states.ts.md#interface-statusTone) | function | ×1 | ×1 |  | `src/frontend/features/factory/states.ts:46-53` |
| [`taskBrief`](factory/taskBrief.ts.md#interface-taskBrief) | function | ×1 | ×1 | `lastMessage` shows as the final message once the task is finished. | `src/frontend/features/factory/taskBrief.ts:7-14` |
| [`useBrainstorm`](factory/panel/useBrainstorm.ts.md#interface-useBrainstorm) | function | ×1 | ×1 | The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays. | `src/frontend/features/factory/panel/useBrainstorm.ts:48-107` |
| [`useCardRuns`](factory/panel/cardRuns.ts.md#interface-useCardRuns) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/cardRuns.ts:15-39` |
| [`useFactoryRepos`](factory/useFactoryRepos.ts.md#interface-useFactoryRepos) | function | ×1 | ×1 | Answers the registered repo at a directory; registers its checkout first when the factory does not know it yet. | `src/frontend/features/factory/useFactoryRepos.ts:13-25` |
| [`useOlderTasks`](factory/useFactoryTasks.ts.md#interface-useOlderTasks) | function | ×1 | ×1 | The finished tasks of `repo` that `current` lacks, read only while `isWanted`: the factory then looks at every task… | `src/frontend/features/factory/useFactoryTasks.ts:49-58` |
| [`useOpenedTask`](factory/useFactoryTasks.ts.md#interface-useOpenedTask) | function | ×1 | ×1 | The opened task `id`: `task` is its row in a list already read, at once, `detail` the whole task once read. A task no… | `src/frontend/features/factory/useFactoryTasks.ts:136-140` |
| [`usePlanPages`](factory/panel/usePlanPages.ts.md#interface-usePlanPages) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/usePlanPages.ts:23-42` |
| [`useSessionWaves`](factory/panel/useSessionWaves.ts.md#interface-useSessionWaves) | function | ×1 | ×3 | The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi… | `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` |
| [`useSetupQuestion`](factory/panel/setup/useSetupQuestion.ts.md#interface-useSetupQuestion) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` |
| [`useTaskReview`](factory/taskReview.ts.md#interface-useTaskReview) | function | ×1 | ×1 | The diff of task `taskId` and the pending review comments on it, which are kept across reloads. | `src/frontend/features/factory/taskReview.ts:22-53` |
| [`useTaskSession`](factory/useTaskSession.ts.md#interface-useTaskSession) | function | ×1 | ×1 | The transcript of the session `sessionId`, empty while that is not known yet. | `src/frontend/features/factory/useTaskSession.ts:73-88` |
| [`useTaskTimeline`](factory/useTaskTimeline.ts.md#interface-useTaskTimeline) | function | ×1 | ×1 | The timeline of task `taskId`, in append order; key the owner by the task. | `src/frontend/features/factory/useTaskTimeline.ts:79-101` |
| [`useWaveDetail`](factory/useFactoryTasks.ts.md#interface-useWaveDetail) | function | ×1 | ×1 | The whole wave `id`; `wave` is its row, undefined until listed. | `src/frontend/features/factory/useFactoryTasks.ts:143-145` |
| [`withImages`](factory/requestImages.tsx.md#interface-withImages) | function | ×1 | ×1 | `text` followed by the stored images' paths: the factory takes text only, the coder opens the paths. | `src/frontend/features/factory/requestImages.tsx:9-11` |

**`isWaveFinal`** · `src/frontend/features/factory/panel/waveTone.ts:5` · constant · ×5 files · ×8 uses

```ts
export const isWaveFinal
```

**`DocumentTarget`** · `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` · interface · ×4 files · ×5 uses

```ts
export interface DocumentTarget
```

`documentId` is the id of a card, or of a wave or task, which has no document.

**`OVERVIEW_TAB`** · `src/frontend/features/factory/panel/brainstormDocument.ts:5` · constant · ×4 files · ×7 uses

```ts
export const OVERVIEW_TAB
```

**`DocumentTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:7` · type · ×3 files · ×4 uses

```ts
export type DocumentTab
```

OVERVIEW_TAB or a specification's record id.

**`DocumentView`** · `src/frontend/features/factory/panel/brainstormDocument.ts:15` · type · ×3 files · ×4 uses

```ts
export type DocumentView
```

**`PlanCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:78-102` · interface · ×3 files · ×6 uses

```ts
export interface PlanCard extends CardBase
```

**`isWaveFinal`** · `src/frontend/features/factory/states.ts:74` · re-export · ×3 files · ×6 uses

Defined in [`src/frontend/features/factory/panel/waveTone.ts`](factory/panel/waveTone.ts.md#interface-isWaveFinal)

**`parseFactoryPath`** · `src/frontend/features/factory/items.ts:12-15` · function · ×3 files · ×3 uses

```ts
export function parseFactoryPath(path: string): { repo: string; taskId: string | null }
```

**`useAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function useAgentWindow(): OpenAgentWindow | null
```

Null where there is no place to open an agent's page, as on the phone.

**`useFactoryTasks`** · `src/frontend/features/factory/useFactoryTasks.ts:32-46` · function · ×3 files · ×3 uses

```ts
export function useFactoryTasks(repo: string | null): { tasks: FactoryTask[]; waves: FactoryWaveRow[]; error: string | null; isRead: boolean; refresh: () => Promise<void> }
```

The unfinished and recently finished tasks of the repo at path `repo`, newest first, and its waves; null reads nothing.

- Both lists stay empty until both were read, and a running task is left out while the wave it names is not listed yet
- Kept current while a view of the repo is visible; `refresh` reads again after a change this page made
- A failed read keeps the last tasks and waves

**`waveTone`** · `src/frontend/features/factory/panel/waveTone.ts:7-12` · function · ×3 files · ×3 uses

```ts
export function waveTone(wave: FactoryWaveRow): StatusTone
```

**`AgentWindowContext`** · `src/frontend/features/factory/panel/agentWindow.ts:12` · constant · ×2 files · ×4 uses

```ts
export const AgentWindowContext
```

**`ConventionalTitle`** · `src/frontend/features/factory/panel/PlanTree.tsx:343-351` · function · ×2 files · ×2 uses

```tsx
export function ConventionalTitle({ title, className }: { title: string; className?: string })
```

A conventional commit title with its scope, else its type, as a tag.

**`FactoryGraphPage`** · `src/frontend/features/factory/panel/FactoryGraphPage.tsx:18-51` · function · ×2 files · ×2 uses

```tsx
export function FactoryGraphPage({ brainstormRef, origin, ownIds, isShown, onOpenItem, viewSwitch }: {
  brainstormRef: BrainstormRef
  origin: string | null
  /** The ids the page's session owns records as. */
  ownIds: readonly string[]
  isShown: boolean
  onOpenItem: (target: DocumentTarget, title: string) => void
  /** Leads back to what the graph is a view of. */
  viewSwitch?: ReactNode
})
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

**`taskStatusLine`** · `src/frontend/features/factory/states.ts:38-44` · function · ×2 files · ×2 uses

```ts
export function taskStatusLine(task: Pick<FactoryTask, "state" | "interrupted" | "round"> & Partial<Pick<FactoryTask, "reason">>): string
```

The shown state, the round once the first one started, and until when the task waits for a rate limit.

**`taskTone`** · `src/frontend/features/factory/states.ts:56-60` · function · ×2 files · ×2 uses

```ts
export function taskTone(task: Pick<FactoryTask, "state" | "interrupted" | "running">): StatusTone
```

Tone of a task's dot: its state's, pulsing only while a runner holds the task.

**`waveName`** · `src/frontend/features/factory/waveTree.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function waveName(wave: Pick<FactoryWaveRow, "tag">): string
```

The last segment of the wave's tag.

**`waveTone`** · `src/frontend/features/factory/states.ts:74` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/factory/panel/waveTone.ts`](factory/panel/waveTone.ts.md#interface-waveTone)

**`AGENT_VIEW`** · `src/frontend/features/factory/panel/agentWindow.ts:7` · constant · ×1 files · ×2 uses

```ts
export const AGENT_VIEW
```

The kind under which an agent's page is known to the snap views.

**`AgentLine`** · `src/frontend/features/factory/panel/AgentLine.tsx:25-38` · function · ×1 files · ×1 uses

```tsx
export function AgentLine({ role, name, tier, tokens, cost, onOpen, size = "dense" }: AgentLineProps): ReactNode
```

**`BrainstormData`** · `src/frontend/features/factory/panel/useBrainstorm.ts:14-32` · interface · ×1 files · ×1 uses

```ts
export interface BrainstormData
```

**`FINISHED_STATES`** · `src/frontend/features/factory/states.ts:35` · constant · ×1 files · ×2 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

**`FactoryDocs`** · `src/frontend/features/factory/panel/FactoryDocs.tsx:121-135` · function · ×1 files · ×1 uses

```tsx
export function FactoryDocs({ repo, shownPart, onOpenPart }: { repo: string; shownPart: string | null; onOpenPart: (role: MapViewRole, name: string) => void })
```

`onOpenPart` gets the role whose view holds the part.

**`FactoryItemPage`** · `src/frontend/features/factory/panel/FactoryItemPage.tsx:44-146` · function · ×1 files · ×1 uses

```tsx
export function FactoryItemPage({ brainstormRef, origin, itemId, tab, view, onSelectTab, onSelectView, isShown, discussion, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  tab: DocumentTab
  view: DocumentView
  /** Shows the document on `tab`. */
  onSelectTab: (tab: DocumentTab) => void
  onSelectView: (view: DocumentView) => void
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
})
```

**`FactorySidebar`** · `src/frontend/features/factory/panel/FactorySidebar.tsx:103-145` · function · ×1 files · ×2 uses

```tsx
export function FactorySidebar({ brainstormRef, isFactorySession, firstScope, origin, otherOwnIds = NO_IDS, isShown, error = null, planHere, ...items }: {
  brainstormRef: BrainstormRef
  /** Whether the session has plans or waves of its own; else the repository's plans show in full. */
  isFactorySession: boolean
  /** Whose plans show until the user switches; else what they last switched to. */
  firstScope?: PlanScope
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
} & Pick<FactoryBrainstormProps, "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">)
```

The factory overview of the brainstorm's repository, read only while `isShown`.

**`LazyChangelogView`** · `src/frontend/features/factory/LazyFactory.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyChangelogView
```

**`LazyFactorySurface`** · `src/frontend/features/factory/LazyFactory.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyFactorySurface
```

**`OpenAgentWindow`** · `src/frontend/features/factory/panel/agentWindow.ts:10` · type · ×1 files · ×1 uses

```ts
export type OpenAgentWindow
```

Takes the factory's handle of the agent: `coder:<taskId>`, `orchestrator:<waveId>`, ...

**`OverviewActions`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:33-41` · interface · ×1 files · ×1 uses

```tsx
export interface OverviewActions
```

**`OverviewCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:103` · type · ×1 files · ×2 uses

```ts
export type OverviewCard
```

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` · interface · ×1 files · ×2 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

**`RefusalNotice`** · `src/frontend/features/factory/panel/BrainstormCards.tsx:403-410` · function · ×1 files · ×1 uses

```tsx
export function RefusalNotice({ refusal, onDismiss }: { refusal: string; onDismiss: () => void })
```

**`SessionFactory`** · `src/frontend/features/factory/panel/useSessionWaves.ts:11-23` · interface · ×1 files · ×5 uses

```ts
export interface SessionFactory
```

**`SlimTreeContext`** · `src/frontend/features/factory/panel/PlanTree.tsx:52` · constant · ×1 files · ×2 uses

```tsx
export const SlimTreeContext
```

Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways.

**`SpecificationDetails`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:181-193` · function · ×1 files · ×1 uses

```tsx
export function SpecificationDetails({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

What a specification asks for and the work on it, its texts edited in place.

**`SpecificationLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:37-47` · interface · ×1 files · ×1 uses

```ts
export interface SpecificationLine
```

**`WAITING_STATES`** · `src/frontend/features/factory/states.ts:26` · constant · ×1 files · ×1 uses

```ts
export const WAITING_STATES: readonly FactoryShownState[]
```

States that wait on the supervisor or the user.

**`WaveAnalytics`** · `src/frontend/features/factory/panel/WaveAnalytics.tsx:58-88` · function · ×1 files · ×2 uses

```tsx
export function WaveAnalytics({ waves }: { waves: Wave[] }): ReactNode
```

**`isOwnedBy`** · `src/frontend/features/factory/panel/brainstormOverview.ts:106-107` · constant · ×1 files · ×1 uses

```ts
export const isOwnedBy
```

Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none.

**`knownState`** · `src/frontend/features/factory/states.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function knownState(state: FactoryTaskState): FactoryShownState
```

`unknown` for a state this frontend does not know.

**`sessionPlaceholder`** · `src/frontend/features/factory/useTaskSession.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function sessionPlaceholder({ transcript, error }: TaskSessionRead): string | null
```

What stands in the place of the transcript, null when there are messages to draw.

**`shownState`** · `src/frontend/features/factory/states.ts:7-10` · function · ×1 files · ×3 uses

```ts
export function shownState(task: Pick<FactoryTask, "state" | "interrupted">): FactoryShownState
```

The state the screens show for `task`: `interrupted` before any other, `starting` until it has one.

**`startTask`** · `src/frontend/features/factory/useFactoryTasks.ts:166-169` · function · ×1 files · ×1 uses

```ts
export async function startTask(body: FactoryTaskStart): Promise<void>
```

Resolves once the factory accepted the task and its repo's list was read again; rejects with the refusal.

**`statusTone`** · `src/frontend/features/factory/states.ts:46-53` · function · ×1 files · ×1 uses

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

**`useBrainstorm`** · `src/frontend/features/factory/panel/useBrainstorm.ts:48-107` · function · ×1 files · ×1 uses

```ts
export function useBrainstorm(brainstormRef: BrainstormRef | null, origin: string | null, isShown = true): BrainstormData
```

The brainstorm of `brainstormRef`, kept current while it shows; hidden, or after a failed read, the last answer stays.

- Changes run as the session `origin`; the factory refuses one without it
- An add or edit settles once the brainstorm was read again, a purge with its call; each rejects as its call did

**`useCardRuns`** · `src/frontend/features/factory/panel/cardRuns.ts:15-39` · function · ×1 files · ×1 uses

```ts
export function useCardRuns(): CardRuns
```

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

**`usePlanPages`** · `src/frontend/features/factory/panel/usePlanPages.ts:23-42` · function · ×1 files · ×1 uses

```ts
export function usePlanPages(brainstormRef: BrainstormRef | null, origin: string | null, isShown: boolean)
```

**`useSessionWaves`** · `src/frontend/features/factory/panel/useSessionWaves.ts:87-103` · function · ×1 files · ×3 uses

```ts
export function useSessionWaves(sessionId: string | null): SessionFactory
```

The factory's part of session `sessionId`, kept current while its tab shows; null, e.g. for a thread without a Pi session, reads nothing.

**`useSetupQuestion`** · `src/frontend/features/factory/panel/setup/useSetupQuestion.ts:12-37` · function · ×1 files · ×1 uses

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

**`withImages`** · `src/frontend/features/factory/requestImages.tsx:9-11` · function · ×1 files · ×1 uses

```tsx
export function withImages(text: string, paths: readonly string[]): string
```

`text` followed by the stored images' paths: the factory takes text only, the coder opens the paths.
