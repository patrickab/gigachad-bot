# `src/frontend/features/threads`

Gives desktop and phone views the live state of agent threads and the actions a user can take on them.

An agent thread is a conversation with a coding agent, run by one of several harnesses (agent programs). This directory holds what the desktop and phone views of a thread share, such as status dots, the checkout and folder a session belongs to, the branches a new session can start from, workspace state with the steps and progress of its review and merge, which sessions have factory waves at work, waiting messages and secret requests, so that both follow the same rules, and parts that the desktop alone uses, such as usage sums and the check of what a harness can do.

A view that reads a thread's conversation, usage or secret requests here holds the thread live while it is mounted; workspace state is polled instead, and status dots follow the session lists. Actions go to the backend as requests, and their effect comes back as live events on the thread. Forking answers with the new thread instead. Removing turns reads the thread again, because the engine announces no removed items. Messages the agent has not read yet normally wait in the engine's own queue. A message the engine refused because it must be replaced first is held in the browser instead, by the agent tab, the desktop chat beside a file and the phone's conversation alike. While a held message waits, a new prompt is held behind it, and once sending a held one failed, every later message is. Held messages go out one per ended turn, even after the user switches tabs, but are lost on a page reload. Each carries a key of its own that the engine takes only once, so one whose send got no answer is simply sent again.

## Boundaries

- Must not import the editor feature
- Optional controls are decided by a harness's capabilities, never by its name
- Features that draw special transcript items register their renderers here; the registration runs only if something imports the feature's module

## Where to change

- Add a user action on a thread, such as another way to fork it or remove turns: `src/frontend/features/threads/useThread.ts`
- Change what a session's status dot means or which one a group shows: `src/frontend/features/threads/threadSessions.ts`
- Change which repository or worktree a session is listed under: `src/frontend/features/threads/sessionCheckouts.ts`
- Let a feature draw its own kind of transcript item: `src/frontend/features/threads/renderers.ts`
- Change how unread messages are listed, edited or sent at once: `src/frontend/features/threads/PendingMessages.tsx`
- Change when a message is held in the browser, repeated or taken back: `src/frontend/features/threads/useThreadFollowUps.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`PendingMessages.tsx`](threads/PendingMessages.tsx.md)     | The list of messages an agent has not read yet, shown above the message box, each to edit, remove or send now. |
| [`SecretRequestCard.tsx`](threads/SecretRequestCard.tsx.md) | The card in which a user answers or declines an agent's request for a secret such as a password or token. |
| [`WorkspaceProgress.tsx`](threads/WorkspaceProgress.tsx.md) | How far the gates of a workspace's merge or full run are, for desktop and phone: the share and time left, and the list… |
| [`WorkspaceSteps.tsx`](threads/WorkspaceSteps.tsx.md)       | Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone |
| [`mergeSteps.ts`](threads/mergeSteps.ts.md)                 | Turns a workspace's record into the steps to its target: review and fix rounds, merge and full run |
| [`renderers.ts`](threads/renderers.ts.md)                   | The registry through which features add their own rendering for special items in an agent thread's transcript. |
| [`sessionCheckouts.ts`](threads/sessionCheckouts.ts.md)     | Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone. |
| [`skillText.ts`](threads/skillText.ts.md)                   | Recognises the skill text a sent message starts with and shows it as the short `/skill:` call the user typed. |
| [`threadLists.ts`](threads/threadLists.ts.md)               | Gives components the catalogue of agent engines and their models. |
| [`threadSessions.ts`](threads/threadSessions.ts.md)         | Gives components the live session lists, each session's status dot and the match of a search by title and folder. |
| [`threadUsage.ts`](threads/threadUsage.ts.md)               | Gives components an agent thread's token and cost totals, kept current while the thread is shown. |
| [`threadWorkspace.ts`](threads/threadWorkspace.ts.md)       | Gives components the state of an agent thread's workspace, its status label and actions, and the unmerged threads. |
| [`useSupervisedWork.ts`](threads/useSupervisedWork.ts.md)   | Tells the session inbox which supervising sessions have factory waves building, reviewing or merging. |
| [`useThread.ts`](threads/useThread.ts.md)                   | Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it. |
| [`useThreadBranches.ts`](threads/useThreadBranches.ts.md)   | The branches a new session in a folder can start from, for the desktop's and the phone's start screen. They change… |
| [`useThreadFollowUps.ts`](threads/useThreadFollowUps.ts.md) | Sends a view's message or holds it in the browser, and sends held ones one by one as the agent's turns end. |
| [`useThreadSecrets.ts`](threads/useThreadSecrets.ts.md)     | Keeps the list of secrets an agent thread is asking for and sends the user's answers. |
| [`useThreadShell.ts`](threads/useThreadShell.ts.md)         | Runs a shell command the user typed with `!` or `!!` in an agent thread's folder. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/features/mobile/factory/`](mobile/factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/findings/`](pi/findings.md)
- [`src/frontend/features/schedules/`](schedules.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](threads/useThread.ts.md#interface-useThreadSelector) | function | ×16 | ×63 | Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes… | `src/frontend/features/threads/useThread.ts:107-112` |
| [`usePiRepositories`](threads/sessionCheckouts.ts.md#interface-usePiRepositories) | function | ×11 | ×13 | The checkouts under `~/git`, empty until read. | `src/frontend/features/threads/sessionCheckouts.ts:21-23` |
| [`piSessionRepository`](threads/sessionCheckouts.ts.md#interface-piSessionRepository) | function | ×10 | ×11 | The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows… | `src/frontend/features/threads/sessionCheckouts.ts:31-39` |
| [`useSessionRows`](threads/threadSessions.ts.md#interface-useSessionRows) | function | ×10 | ×12 | The rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:21-25` |
| [`useThreadWorkspaceState`](threads/threadWorkspace.ts.md#interface-useThreadWorkspaceState) | function | ×7 | ×8 | The thread's workspace and preview, null until read (`error` says why when the first read failed). | `src/frontend/features/threads/threadWorkspace.ts:16-20` |
| [`useSessionStatuses`](threads/threadSessions.ts.md#interface-useSessionStatuses) | function | ×6 | ×6 | The dot of every row in `rows`, keyed by row key, with the subagents at work read again while the page is visible. | `src/frontend/features/threads/threadSessions.ts:103-108` |
| [`sessionStatusMark`](threads/threadSessions.ts.md#interface-sessionStatusMark) | function | ×4 | ×4 | The dot of a session's state at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:58-77` |
| [`useHarnessCatalog`](threads/threadLists.ts.md#interface-useHarnessCatalog) | function | ×4 | ×5 | The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). | `src/frontend/features/threads/threadLists.ts:13-16` |
| [`useThreadActions`](threads/useThread.ts.md#interface-useThreadActions) | function | ×4 | ×4 | The actions on `threadId`, stable for the thread. | `src/frontend/features/threads/useThread.ts:124-127` |
| [`HarnessItem`](threads/renderers.ts.md#interface-HarnessItem) | type | ×2 | ×3 |  | `src/frontend/features/threads/renderers.ts:10` |
| [`PendingMessages`](threads/PendingMessages.tsx.md#interface-PendingMessages) | function | ×2 | ×2 |  | `src/frontend/features/threads/PendingMessages.tsx:29-93` |
| [`WorkspaceSteps`](threads/WorkspaceSteps.tsx.md#interface-WorkspaceSteps) | function | ×2 | ×2 |  | `src/frontend/features/threads/WorkspaceSteps.tsx:43-86` |
| [`isSessionNamed`](threads/threadSessions.ts.md#interface-isSessionNamed) | function | ×2 | ×2 | Whether every word of `query` stands in the title or folder of `row`, ignoring case. | `src/frontend/features/threads/threadSessions.ts:36-39` |
| [`piSessionFolder`](threads/sessionCheckouts.ts.md#interface-piSessionFolder) | function | ×2 | ×3 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/threads/sessionCheckouts.ts:56-59` |
| [`piSessionPlace`](threads/sessionCheckouts.ts.md#interface-piSessionPlace) | function | ×2 | ×2 | Where a session ran, as a list names it: its checkout and named worktree, else its folder. | `src/frontend/features/threads/sessionCheckouts.ts:62-67` |
| [`registerItemRenderer`](threads/renderers.ts.md#interface-registerItemRenderer) | function | ×2 | ×2 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:30-32` |
| [`registerUiPartRenderer`](threads/renderers.ts.md#interface-registerUiPartRenderer) | function | ×2 | ×6 | Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool. | `src/frontend/features/threads/renderers.ts:41-43` |
| [`splitSkill`](threads/skillText.ts.md#interface-splitSkill) | function | ×2 | ×4 | A prompt's text split into the skill block it opens with, if any, and the text after it. | `src/frontend/features/threads/skillText.ts:14-17` |
| [`startBranchOf`](threads/useThreadBranches.ts.md#interface-startBranchOf) | function | ×2 | ×4 | The branch to start from: the picked one while it is still offered, else the current one. | `src/frontend/features/threads/useThreadBranches.ts:21-24` |
| [`typedPrompt`](threads/skillText.ts.md#interface-typedPrompt) | function | ×2 | ×3 | A prompt as the user typed it: a skill it loaded as its call. | `src/frontend/features/threads/skillText.ts:20-23` |
| [`unmergedWarning`](threads/threadWorkspace.ts.md#interface-unmergedWarning) | function | ×2 | ×3 | What to tell the user before the thread is archived or deleted, null without unmerged work. Both release the worktree,… | `src/frontend/features/threads/threadWorkspace.ts:45-49` |
| [`usePiRepositoriesRead`](threads/sessionCheckouts.ts.md#interface-usePiRepositoriesRead) | function | ×2 | ×2 | The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/threads/sessionCheckouts.ts:15-18` |
| [`useThreadBranches`](threads/useThreadBranches.ts.md#interface-useThreadBranches) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadBranches.ts:13-18` |
| [`useThreadCapabilities`](threads/useThread.ts.md#interface-useThreadCapabilities) | function | ×2 | ×2 | The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read. | `src/frontend/features/threads/useThread.ts:133-140` |
| [`useThreadConfiguration`](threads/useThread.ts.md#interface-useThreadConfiguration) | function | ×2 | ×2 | The thread's configuration, read on mount and by `readAgain`; undefined meanwhile, after a failure and for a null id. | `src/frontend/features/threads/useThread.ts:23-28` |
| [`useThreadFollowUps`](threads/useThreadFollowUps.ts.md#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:248-255` |
| [`useThreadSecrets`](threads/useThreadSecrets.ts.md#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:24-77` |
| [`useWholeTranscript`](threads/useThread.ts.md#interface-useWholeTranscript) | function | ×2 | ×2 | Load the rest of the transcript in the background while `isShown`, again after each reload; whether some of it is still… | `src/frontend/features/threads/useThread.ts:117-121` |
| [`workspaceJob`](threads/threadWorkspace.ts.md#interface-workspaceJob) | function | ×2 | ×2 | The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn. | `src/frontend/features/threads/threadWorkspace.ts:52-56` |
| [`workspaceStatus`](threads/threadWorkspace.ts.md#interface-workspaceStatus) | function | ×2 | ×2 | The one thing the owner must know first, as the bar's short label. | `src/frontend/features/threads/threadWorkspace.ts:97-107` |
| [`workspaceSteps`](threads/mergeSteps.ts.md#interface-workspaceSteps) | function | ×2 | ×2 |  | `src/frontend/features/threads/mergeSteps.ts:100-119` |
| [`ACTION_LABELS`](threads/threadWorkspace.ts.md#interface-ACTION_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/threads/threadWorkspace.ts:72` |
| [`ACTION_REQUESTS`](threads/threadWorkspace.ts.md#interface-ACTION_REQUESTS) | constant | ×1 | ×2 |  | `src/frontend/features/threads/threadWorkspace.ts:67-70` |
| [`GateProgress`](threads/WorkspaceProgress.tsx.md#interface-GateProgress) | type | ×1 | ×1 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:11` |
| [`SecretRequestCard`](threads/SecretRequestCard.tsx.md#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:18-76` |
| [`SessionStatusMark`](threads/threadSessions.ts.md#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: its tone, whether only its ring shows, and its accessible name. | `src/frontend/features/threads/threadSessions.ts:42-46` |
| [`SkillBlock`](threads/skillText.ts.md#interface-SkillBlock) | interface | ×1 | ×1 | A skill file a prompt loaded, as the harness expanded it at the prompt's start. | `src/frontend/features/threads/skillText.ts:4-9` |
| [`ThreadActions`](threads/useThread.ts.md#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:30-50` |
| [`TimeLeft`](threads/WorkspaceProgress.tsx.md#interface-TimeLeft) | function | ×1 | ×1 | The time left of `progress`, kept current; nothing while unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:128-131` |
| [`UiPartItem`](threads/renderers.ts.md#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:11` |
| [`compactAfterTurn`](threads/useThreadFollowUps.ts.md#interface-compactAfterTurn) | function | ×1 | ×1 | Compact the thread once its turn ended: at once it would abort the turn. A later call replaces one still waiting. | `src/frontend/features/threads/useThreadFollowUps.ts:221-239` |
| [`heldSupervisedWork`](threads/useSupervisedWork.ts.md#interface-heldSupervisedWork) | function | ×1 | ×1 | Finds the factory work of a session in the last answer read; reads nothing itself. | `src/frontend/features/threads/useSupervisedWork.ts:37-39` |
| [`isSessionInside`](threads/sessionCheckouts.ts.md#interface-isSessionInside) | function | ×1 | ×1 | Whether `row`, resolved to its checkout `repository`, belongs to `directory`: its checkout (else its cwd) lies inside… | `src/frontend/features/threads/sessionCheckouts.ts:70-72` |
| [`mergeFailure`](threads/mergeSteps.ts.md#interface-mergeFailure) | function | ×1 | ×1 | Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it. A conflict… | `src/frontend/features/threads/mergeSteps.ts:90-96` |
| [`offeredActions`](threads/threadWorkspace.ts.md#interface-offeredActions) | function | ×1 | ×2 | The actions the factory accepts in the workspace's state. | `src/frontend/features/threads/threadWorkspace.ts:118-123` |
| [`overallShare`](threads/WorkspaceProgress.tsx.md#interface-overallShare) | function | ×1 | ×1 | All gates' share of 0 to 1. | `src/frontend/features/threads/WorkspaceProgress.tsx:44-50` |
| [`piSessionWorktree`](threads/sessionCheckouts.ts.md#interface-piSessionWorktree) | function | ×1 | ×1 | Branch folder of a session that ran in a worktree of its own name, else null. | `src/frontend/features/threads/sessionCheckouts.ts:50-53` |
| [`piSessionsInside`](threads/sessionCheckouts.ts.md#interface-piSessionsInside) | function | ×1 | ×1 | Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it. | `src/frontend/features/threads/sessionCheckouts.ts:75-77` |
| [`renderHarnessItem`](threads/renderers.ts.md#interface-renderHarnessItem) | function | ×1 | ×1 | `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:35-38` |
| [`renderUiPart`](threads/renderers.ts.md#interface-renderUiPart) | function | ×1 | ×1 | `part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:46-49` |
| [`sessionGroupMark`](threads/threadSessions.ts.md#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/threads/threadSessions.ts:83-86` |
| [`timeLeftMs`](threads/WorkspaceProgress.tsx.md#interface-timeLeftMs) | function | ×1 | ×1 | The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:53-58` |
| [`useFailedCompaction`](threads/useThreadFollowUps.ts.md#interface-useFailedCompaction) | function | ×1 | ×1 | Why the thread's held compaction failed, undefined when none did, and what forgets it once shown. | `src/frontend/features/threads/useThreadFollowUps.ts:242-245` |
| [`useHarnesses`](threads/threadLists.ts.md#interface-useHarnesses) | function | ×1 | ×1 | Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/features/threads/threadLists.ts:8-10` |
| [`useHeldWorkspaces`](threads/threadWorkspace.ts.md#interface-useHeldWorkspaces) | function | ×1 | ×1 | The workspace of each of `threadIds` that has one, from what `useWatchedThreadWorkspace` read; reads nothing itself. | `src/frontend/features/threads/threadWorkspace.ts:59-62` |
| [`useNowUntil`](threads/threadSessions.ts.md#interface-useNowUntil) | function | ×1 | ×2 | The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. | `src/frontend/features/threads/threadSessions.ts:89-98` |
| [`useSupervisedWork`](threads/useSupervisedWork.ts.md#interface-useSupervisedWork) | function | ×1 | ×1 | Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows`… | `src/frontend/features/threads/useSupervisedWork.ts:42-48` |
| [`useThreadSessionStatus`](threads/threadSessions.ts.md#interface-useThreadSessionStatus) | function | ×1 | ×1 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:28-33` |
| [`useThreadShell`](threads/useThreadShell.ts.md#interface-useThreadShell) | function | ×1 | ×1 | Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused. | `src/frontend/features/threads/useThreadShell.ts:9-13` |
| [`useThreadUsage`](threads/threadUsage.ts.md#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:8-17` |
| [`useUnmergedThreads`](threads/threadWorkspace.ts.md#interface-useUnmergedThreads) | function | ×1 | ×1 | The threads whose workspace holds work not merged yet, read again while the page is visible; a failed read keeps the… | `src/frontend/features/threads/threadWorkspace.ts:38-42` |
| [`useWatchedThreadWorkspace`](threads/threadWorkspace.ts.md#interface-useWatchedThreadWorkspace) | function | ×1 | ×1 | Keeps the thread's workspace read and polled while the caller is mounted and in view. | `src/frontend/features/threads/threadWorkspace.ts:23-32` |

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:107-112` · function · ×16 files · ×63 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).

`select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.

**`usePiRepositories`** · `src/frontend/features/threads/sessionCheckouts.ts:21-23` · function · ×11 files · ×13 uses

```ts
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git`, empty until read.

**`piSessionRepository`** · `src/frontend/features/threads/sessionCheckouts.ts:31-39` · function · ×10 files · ×11 uses

```ts
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in: the deepest one holding its cwd, or whose worktree holds it (`~` never shadows `~/git/x`).

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:21-25` · function · ×10 files · ×12 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of `filter`, newest first, kept live.

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:16-20` · function · ×7 files · ×8 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, null until read (`error` says why when the first read failed).

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:103-108` · function · ×6 files · ×6 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key, with the subagents at work read again while the page is visible.

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:58-77` · function · ×4 files · ×4 uses

```ts
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null
```

The dot of a session's state at `now`, null while idle, read and cold.

- Waiting wins, then a review or merge of the session's work (yellow), running (pulsing) and failed
- Subagents at work after its turn count as running; a failed turn or merge still shows first, as it needs the user
- The session's waves count like its own work, but hide no failure of the session: both at once pulse in turns
- Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:13-16` · function · ×4 files · ×5 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean }
```

The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`).

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:124-127` · function · ×4 files · ×4 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

The actions on `threadId`, stable for the thread.

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:10` · type · ×2 files · ×3 uses

```ts
export type HarnessItem
```

**`PendingMessages`** · `src/frontend/features/threads/PendingMessages.tsx:29-93` · function · ×2 files · ×2 uses

```tsx
export function PendingMessages({ threadId, held = [], onEdit, touch = false }: PendingMessagesProps)
```

**`WorkspaceSteps`** · `src/frontend/features/threads/WorkspaceSteps.tsx:43-86` · function · ×2 files · ×2 uses

```tsx
export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps)
```

**`isSessionNamed`** · `src/frontend/features/threads/threadSessions.ts:36-39` · function · ×2 files · ×2 uses

```ts
export function isSessionNamed(row: SessionRow, query: string): boolean
```

Whether every word of `query` stands in the title or folder of `row`, ignoring case.

**`piSessionFolder`** · `src/frontend/features/threads/sessionCheckouts.ts:56-59` · function · ×2 files · ×3 uses

```ts
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

**`piSessionPlace`** · `src/frontend/features/threads/sessionCheckouts.ts:62-67` · function · ×2 files · ×2 uses

```ts
export function piSessionPlace(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

Where a session ran, as a list names it: its checkout and named worktree, else its folder.

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:30-32` · function · ×2 files · ×2 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:41-43` · function · ×2 files · ×6 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool.

**`splitSkill`** · `src/frontend/features/threads/skillText.ts:14-17` · function · ×2 files · ×4 uses

```ts
export function splitSkill(text: string): { skill?: SkillBlock; text: string }
```

A prompt's text split into the skill block it opens with, if any, and the text after it.

**`startBranchOf`** · `src/frontend/features/threads/useThreadBranches.ts:21-24` · function · ×2 files · ×4 uses

```ts
export function startBranchOf(branches: ThreadBranches | null | undefined, picked: string | null): string | null
```

The branch to start from: the picked one while it is still offered, else the current one.

**`typedPrompt`** · `src/frontend/features/threads/skillText.ts:20-23` · function · ×2 files · ×3 uses

```ts
export function typedPrompt(sent: string): string
```

A prompt as the user typed it: a skill it loaded as its call.

**`unmergedWarning`** · `src/frontend/features/threads/threadWorkspace.ts:45-49` · function · ×2 files · ×3 uses

```ts
export async function unmergedWarning(threadId: string, title: string, action: "archive" | "delete"): Promise<string | null>
```

What to tell the user before the thread is archived or deleted, null without unmerged work. Both release the worktree, which commits its open files to the branch.

**`usePiRepositoriesRead`** · `src/frontend/features/threads/sessionCheckouts.ts:15-18` · function · ×2 files · ×2 uses

```ts
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The checkouts under `~/git` (`/api/pi/repos`), empty until read; `isSettled` once a read answered or failed.

**`useThreadBranches`** · `src/frontend/features/threads/useThreadBranches.ts:13-18` · function · ×2 files · ×2 uses

```ts
export function useThreadBranches(cwd: string | null): { branches: ThreadBranches | null | undefined; readAgain: () => void }
```

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:133-140` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read.

**`useThreadConfiguration`** · `src/frontend/features/threads/useThread.ts:23-28` · function · ×2 files · ×2 uses

```ts
export function useThreadConfiguration(threadId: ThreadId | null)
```

The thread's configuration, read on mount and by `readAgain`; undefined meanwhile, after a failure and for a null id.

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:248-255` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups, shared by every view of the thread.

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:24-77` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

**`useWholeTranscript`** · `src/frontend/features/threads/useThread.ts:117-121` · function · ×2 files · ×2 uses

```ts
export function useWholeTranscript(threadId: string, isShown = true): boolean
```

Load the rest of the transcript in the background while `isShown`, again after each reload; whether some of it is still missing.

**`workspaceJob`** · `src/frontend/features/threads/threadWorkspace.ts:52-56` · function · ×2 files · ×2 uses

```ts
export function workspaceJob({ state, follow_up: followUp }: ThreadWorkspace): WorkspaceJob | null
```

The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn.

**`workspaceStatus`** · `src/frontend/features/threads/threadWorkspace.ts:97-107` · function · ×2 files · ×2 uses

```ts
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus
```

The one thing the owner must know first, as the bar's short label.

**`workspaceSteps`** · `src/frontend/features/threads/mergeSteps.ts:100-119` · function · ×2 files · ×2 uses

```ts
export function workspaceSteps(workspace: ThreadWorkspace, isAgentWorking: boolean): WorkspaceStep[]
```

**`ACTION_LABELS`** · `src/frontend/features/threads/threadWorkspace.ts:72` · constant · ×1 files · ×1 uses

```ts
export const ACTION_LABELS: Record<WorkspaceAction, string>
```

**`ACTION_REQUESTS`** · `src/frontend/features/threads/threadWorkspace.ts:67-70` · constant · ×1 files · ×2 uses

```ts
export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>>
```

**`GateProgress`** · `src/frontend/features/threads/WorkspaceProgress.tsx:11` · type · ×1 files · ×1 uses

```tsx
export type GateProgress
```

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:18-76` · function · ×1 files · ×1 uses

```tsx
export function SecretRequestCard({ request, onAnswer, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onDecline: () => Promise<void>
})
```

**`SessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:42-46` · interface · ×1 files · ×1 uses

```ts
export interface SessionStatusMark
```

A session's dot: its tone, whether only its ring shows, and its accessible name.

**`SkillBlock`** · `src/frontend/features/threads/skillText.ts:4-9` · interface · ×1 files · ×1 uses

```ts
export interface SkillBlock
```

A skill file a prompt loaded, as the harness expanded it at the prompt's start.

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:30-50` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

**`TimeLeft`** · `src/frontend/features/threads/WorkspaceProgress.tsx:128-131` · function · ×1 files · ×1 uses

```tsx
export function TimeLeft({ progress }: { progress: GateProgress })
```

The time left of `progress`, kept current; nothing while unknown.

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:11` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

**`compactAfterTurn`** · `src/frontend/features/threads/useThreadFollowUps.ts:221-239` · function · ×1 files · ×1 uses

```ts
export function compactAfterTurn(threadId: string, instructions: string): void
```

Compact the thread once its turn ended: at once it would abort the turn. A later call replaces one still waiting.

**`heldSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function heldSupervisedWork(): (row: SessionRow) => FactoryWork | undefined
```

Finds the factory work of a session in the last answer read; reads nothing itself.

**`isSessionInside`** · `src/frontend/features/threads/sessionCheckouts.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function isSessionInside(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean
```

Whether `row`, resolved to its checkout `repository`, belongs to `directory`: its checkout (else its cwd) lies inside it.

**`mergeFailure`** · `src/frontend/features/threads/mergeSteps.ts:90-96` · function · ×1 files · ×1 uses

```ts
export function mergeFailure({ state, last_land: landing, follow_up: followUp, conflict }: ThreadWorkspace): string | null
```

Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it.
 A conflict without a failed merge is from bringing the target in: the backend hands it to the agent.

**`offeredActions`** · `src/frontend/features/threads/threadWorkspace.ts:118-123` · function · ×1 files · ×2 uses

```ts
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[]
```

The actions the factory accepts in the workspace's state.

**`overallShare`** · `src/frontend/features/threads/WorkspaceProgress.tsx:44-50` · function · ×1 files · ×1 uses

```tsx
export function overallShare(progress: GateProgress, now: number): number
```

All gates' share of 0 to 1.

**`piSessionWorktree`** · `src/frontend/features/threads/sessionCheckouts.ts:50-53` · function · ×1 files · ×1 uses

```ts
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

Branch folder of a session that ran in a worktree of its own name, else null.

**`piSessionsInside`** · `src/frontend/features/threads/sessionCheckouts.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

Rows belonging to `directory`: those whose checkout (worktrees under their main checkout) lies inside it.

**`renderHarnessItem`** · `src/frontend/features/threads/renderers.ts:35-38` · function · ×1 files · ×1 uses

```ts
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode
```

`item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one.

**`renderUiPart`** · `src/frontend/features/threads/renderers.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode
```

`part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

**`sessionGroupMark`** · `src/frontend/features/threads/threadSessions.ts:83-86` · function · ×1 files · ×1 uses

```ts
export function sessionGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): SessionStatusMark | null
```

The most pressing mark of `statuses` at `now`, null when none has one.

**`timeLeftMs`** · `src/frontend/features/threads/WorkspaceProgress.tsx:53-58` · function · ×1 files · ×1 uses

```tsx
export function timeLeftMs(progress: GateProgress, now: number): number | null
```

The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown.

**`useFailedCompaction`** · `src/frontend/features/threads/useThreadFollowUps.ts:242-245` · function · ×1 files · ×1 uses

```ts
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void]
```

Why the thread's held compaction failed, undefined when none did, and what forgets it once shown.

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls.

**`useHeldWorkspaces`** · `src/frontend/features/threads/threadWorkspace.ts:59-62` · function · ×1 files · ×1 uses

```ts
export function useHeldWorkspaces(threadIds: readonly string[]): ReadonlyMap<string, ThreadWorkspace>
```

The workspace of each of `threadIds` that has one, from what `useWatchedThreadWorkspace` read; reads nothing itself.

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:89-98` · function · ×1 files · ×2 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen.

**`useSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:42-48` · function · ×1 files · ×1 uses

```ts
export function useSupervisedWork(rows: readonly SessionRow[]): (row: SessionRow) => FactoryWork | undefined
```

Finds the factory work under way of a session, undefined without any; kept current while the page is visible and `rows` holds a session that started a wave.

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:28-33` · function · ×1 files · ×1 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused.

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:8-17` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.

**`useUnmergedThreads`** · `src/frontend/features/threads/threadWorkspace.ts:38-42` · function · ×1 files · ×1 uses

```ts
export function useUnmergedThreads(): ReadonlySet<string>
```

The threads whose workspace holds work not merged yet, read again while the page is visible; a failed read keeps the last answer.

**`useWatchedThreadWorkspace`** · `src/frontend/features/threads/threadWorkspace.ts:23-32` · function · ×1 files · ×1 uses

```ts
export function useWatchedThreadWorkspace(threadId: string): void
```

Keeps the thread's workspace read and polled while the caller is mounted and in view.
