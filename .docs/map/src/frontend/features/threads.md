# `src/frontend/features/threads`

Gives desktop and phone views the live state of agent threads and the actions a user can take on them.

An agent thread is a conversation with a coding agent, run by one of several harnesses (agent programs). This directory holds what the desktop and phone views of a thread share, such as status dots, the checkout and folder a session belongs to, starting a new session and the branches it can start from, workspace state with the steps and progress of its review and merge, which sessions have factory waves at work, waiting messages and requests for secrets or passkeys, so that both follow the same rules, and parts that the desktop alone uses, such as usage sums and the check of what a harness can do.

A view that reads a thread's conversation, usage or secret requests here holds the thread live while it is mounted; workspace state is polled instead, and status dots follow the session lists. Actions go to the backend as requests, and their effect comes back as live events on the thread. Removing turns reads the thread again, because the engine announces no removed items. A thread's slash commands are read only when a view asks, because reading them starts the thread's harness process. While a start view's message holds text, the backend is told which session is about to start, so that it is prepared before the message is sent (`threadStart.tsx`). Messages the agent has not read yet normally wait in the engine's own queue. A message the engine refused because it must be replaced first is held in the browser instead, by the agent tab, the desktop chat beside a file and the phone's conversation alike. While a held message waits, a new prompt is held behind it, and once sending a held one failed, every later message is. Held messages go out one per ended turn, even after the user switches tabs, but are lost on a page reload. Each carries a key of its own that the engine takes only once, so one whose send got no answer is simply sent again.

## Boundaries

- Imports no other feature, and other features import it only where the lint rules list the pair (`src/frontend/eslint.config.mjs`)
- Optional controls of a thread follow its harness's capabilities, not its name (`useThread.ts`)
- Features that draw special transcript items register their renderers here; the registration runs only if something imports the feature's module

## Where to change

- Add a user action on a thread, such as another way to remove turns: `src/frontend/features/threads/useThread.ts`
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
| [`PasskeyApproval.tsx`](threads/PasskeyApproval.tsx.md)     | What the user answers when an agent wants to use the passkey of a site or to register one of its own there. |
| [`PendingMessages.tsx`](threads/PendingMessages.tsx.md)     | The list of messages an agent has not read yet, shown above the message box, each to edit, remove or send now. |
| [`SecretRequestCard.tsx`](threads/SecretRequestCard.tsx.md) | The card in which a user answers or declines an agent's request for a secret such as a password or token. |
| [`WorkspaceProgress.tsx`](threads/WorkspaceProgress.tsx.md) | Shows how far a workspace's merge or full run is: the share done, the time left and the list of checks. |
| [`WorkspaceSteps.tsx`](threads/WorkspaceSteps.tsx.md)       | Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone |
| [`mergeSteps.ts`](threads/mergeSteps.ts.md)                 | Turns a workspace's record into the steps to its target: review and fix rounds, merge and full run |
| [`ownInterrupts.ts`](threads/ownInterrupts.ts.md)           | Which sessions the user just stopped in this app: the thread list cannot tell a stopped run from a finished one. |
| [`renderers.ts`](threads/renderers.ts.md)                   | The registry through which features add their own rendering for special items in an agent thread's transcript. |
| [`sessionCheckouts.ts`](threads/sessionCheckouts.ts.md)     | Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone. |
| [`sessionStandings.ts`](threads/sessionStandings.ts.md)     | The whole status of sessions, with the review or merge of their work and the waves they started: what every list of the… |
| [`skillText.ts`](threads/skillText.ts.md)                   | Recognises the skill text a sent message starts with and shows it as the short `/skill:` call the user typed. |
| [`threadLists.ts`](threads/threadLists.ts.md)               | Gives components the catalogue of agent engines and their models. |
| [`threadSessions.ts`](threads/threadSessions.ts.md)         | Gives components the live session list, each session's status dot and the match of a search by title and folder. |
| [`threadStart.tsx`](threads/threadStart.tsx.md)             | Starting an agent session from the desktop's or the phone's start view: the thread to create, and its announcement to… |
| [`threadUsage.ts`](threads/threadUsage.ts.md)               | Gives components an agent thread's token and cost totals, kept current while the thread is shown. |
| [`threadWorkspace.ts`](threads/threadWorkspace.ts.md)       | Gives components the state of an agent thread's workspace, its status label and actions, and the unmerged threads. |
| [`useSupervisedWork.ts`](threads/useSupervisedWork.ts.md)   | Tells the session inbox which supervising sessions have factory waves building, reviewing or merging. |
| [`useThread.ts`](threads/useThread.ts.md)                   | Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it. |
| [`useThreadBranches.ts`](threads/useThreadBranches.ts.md)   | Gives the start screen the git branches a new agent session in a folder can start from. |
| [`useThreadCommands.ts`](threads/useThreadCommands.ts.md)   | Reads the slash commands an agent thread offers, only once they are asked for. |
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
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/features/mobile/factory/`](mobile/factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/findings/`](pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](pi/repo-map.md)
- [`src/frontend/features/schedules/`](schedules.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](threads/useThread.ts.md#interface-useThreadSelector) | function | ×17 | ×70 | Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes. | `src/frontend/features/threads/useThread.ts:90-95` |
| [`usePiRepositories`](threads/sessionCheckouts.ts.md#interface-usePiRepositories) | function | ×13 | ×15 | The host's checkouts, empty until read. | `src/frontend/features/threads/sessionCheckouts.ts:19-21` |
| [`piSessionRepository`](threads/sessionCheckouts.ts.md#interface-piSessionRepository) | function | ×11 | ×13 | The checkout a session ran in, itself or in one of its worktrees; the deepest one, so `~` never shadows `~/git/x`. | `src/frontend/features/threads/sessionCheckouts.ts:24-33` |
| [`useSessionRows`](threads/threadSessions.ts.md#interface-useSessionRows) | function | ×11 | ×13 | The rows of every session, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:14-18` |
| [`useThreadWorkspaceState`](threads/threadWorkspace.ts.md#interface-useThreadWorkspaceState) | function | ×7 | ×8 | The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed. | `src/frontend/features/threads/threadWorkspace.ts:12-16` |
| [`piSessionFolder`](threads/sessionCheckouts.ts.md#interface-piSessionFolder) | function | ×6 | ×7 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/threads/sessionCheckouts.ts:58-61` |
| [`sessionStatusMark`](threads/threadSessions.ts.md#interface-sessionStatusMark) | function | ×5 | ×5 | The dot of a session at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:59-80` |
| [`useHarnessCatalog`](threads/threadLists.ts.md#interface-useHarnessCatalog) | function | ×4 | ×5 | Every harness with the state of the read; `isSettled` once it answered or failed. | `src/frontend/features/threads/threadLists.ts:13-16` |
| [`useThreadActions`](threads/useThread.ts.md#interface-useThreadActions) | function | ×4 | ×4 |  | `src/frontend/features/threads/useThread.ts:106-109` |
| [`isSessionNamed`](threads/threadSessions.ts.md#interface-isSessionNamed) | function | ×3 | ×3 | Whether every word of `query` stands in the title or folder of `row`, ignoring case. | `src/frontend/features/threads/threadSessions.ts:21-24` |
| [`usePiRepositoriesRead`](threads/sessionCheckouts.ts.md#interface-usePiRepositoriesRead) | function | ×3 | ×3 | The host's checkouts, empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/threads/sessionCheckouts.ts:13-16` |
| [`useSessionStatuses`](threads/threadSessions.ts.md#interface-useSessionStatuses) | function | ×3 | ×3 | The status of every row by its key, kept current while the page is visible. | `src/frontend/features/threads/threadSessions.ts:110-114` |
| [`AnnouncedThread`](threads/threadStart.tsx.md#interface-AnnouncedThread) | function | ×2 | ×2 | Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing. A component… | `src/frontend/features/threads/threadStart.tsx:26-35` |
| [`HarnessItem`](threads/renderers.ts.md#interface-HarnessItem) | type | ×2 | ×2 |  | `src/frontend/features/threads/renderers.ts:6` |
| [`PendingMessages`](threads/PendingMessages.tsx.md#interface-PendingMessages) | function | ×2 | ×2 |  | `src/frontend/features/threads/PendingMessages.tsx:26-90` |
| [`WorkspaceSteps`](threads/WorkspaceSteps.tsx.md#interface-WorkspaceSteps) | function | ×2 | ×2 |  | `src/frontend/features/threads/WorkspaceSteps.tsx:36-84` |
| [`newThreadOf`](threads/threadStart.tsx.md#interface-newThreadOf) | function | ×2 | ×2 |  | `src/frontend/features/threads/threadStart.tsx:18-20` |
| [`piSessionPlace`](threads/sessionCheckouts.ts.md#interface-piSessionPlace) | function | ×2 | ×2 | Where a session ran, as a list names it: its checkout and named worktree, else its folder. | `src/frontend/features/threads/sessionCheckouts.ts:64-69` |
| [`registerItemRenderer`](threads/renderers.ts.md#interface-registerItemRenderer) | function | ×2 | ×2 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:26-28` |
| [`registerUiPartRenderer`](threads/renderers.ts.md#interface-registerUiPartRenderer) | function | ×2 | ×6 | Render the app's own output of `tool` with `render`, in place of an earlier registration. | `src/frontend/features/threads/renderers.ts:37-39` |
| [`splitSkill`](threads/skillText.ts.md#interface-splitSkill) | function | ×2 | ×4 |  | `src/frontend/features/threads/skillText.ts:12-15` |
| [`startBranchOf`](threads/useThreadBranches.ts.md#interface-startBranchOf) | function | ×2 | ×4 | The branch to start from: the picked one while it is still offered, else the current one. | `src/frontend/features/threads/useThreadBranches.ts:15-18` |
| [`typedPrompt`](threads/skillText.ts.md#interface-typedPrompt) | function | ×2 | ×3 | A sent prompt as the user typed it, a loaded skill as `$name`. | `src/frontend/features/threads/skillText.ts:18-21` |
| [`unmergedWarning`](threads/threadWorkspace.ts.md#interface-unmergedWarning) | function | ×2 | ×3 | What to tell the user before the thread is archived or deleted, null without unmerged work. | `src/frontend/features/threads/threadWorkspace.ts:41-45` |
| [`useFollowedStandings`](threads/sessionStandings.ts.md#interface-useFollowedStandings) | function | ×2 | ×2 | Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of… | `src/frontend/features/threads/sessionStandings.ts:20-27` |
| [`useSessionStandings`](threads/sessionStandings.ts.md#interface-useSessionStandings) | function | ×2 | ×2 | Tells the status of each of `rows`, kept current. | `src/frontend/features/threads/sessionStandings.ts:30-33` |
| [`useThreadBranches`](threads/useThreadBranches.ts.md#interface-useThreadBranches) | function | ×2 | ×2 | Branches change behind an open screen: after a refused start, `readAgain`. | `src/frontend/features/threads/useThreadBranches.ts:9-12` |
| [`useThreadCapabilities`](threads/useThread.ts.md#interface-useThreadCapabilities) | function | ×2 | ×2 | What the thread's harness can do, empty until known. Features gate on it, never on a harness name. | `src/frontend/features/threads/useThread.ts:115-122` |
| [`useThreadConfiguration`](threads/useThread.ts.md#interface-useThreadConfiguration) | function | ×2 | ×2 | The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read. | `src/frontend/features/threads/useThread.ts:15-18` |
| [`useThreadFollowUps`](threads/useThreadFollowUps.ts.md#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:237-245` |
| [`useThreadSecrets`](threads/useThreadSecrets.ts.md#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:20-83` |
| [`useWholeTranscript`](threads/useThread.ts.md#interface-useWholeTranscript) | function | ×2 | ×2 | Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing. | `src/frontend/features/threads/useThread.ts:100-104` |
| [`workspaceJob`](threads/threadWorkspace.ts.md#interface-workspaceJob) | function | ×2 | ×2 | The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn. | `src/frontend/features/threads/threadWorkspace.ts:53-57` |
| [`workspaceStatus`](threads/threadWorkspace.ts.md#interface-workspaceStatus) | function | ×2 | ×2 | The one thing the user must know first. | `src/frontend/features/threads/threadWorkspace.ts:98-108` |
| [`workspaceSteps`](threads/mergeSteps.ts.md#interface-workspaceSteps) | function | ×2 | ×2 | Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited. | `src/frontend/features/threads/mergeSteps.ts:108-127` |
| [`ACTION_LABELS`](threads/threadWorkspace.ts.md#interface-ACTION_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/threads/threadWorkspace.ts:73` |
| [`ACTION_REQUESTS`](threads/threadWorkspace.ts.md#interface-ACTION_REQUESTS) | constant | ×1 | ×2 |  | `src/frontend/features/threads/threadWorkspace.ts:68-71` |
| [`GateProgress`](threads/WorkspaceProgress.tsx.md#interface-GateProgress) | type | ×1 | ×1 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:8` |
| [`PasskeyApproval`](threads/PasskeyApproval.tsx.md#interface-PasskeyApproval) | function | ×1 | ×1 |  | `src/frontend/features/threads/PasskeyApproval.tsx:19-47` |
| [`SecretRequestCard`](threads/SecretRequestCard.tsx.md#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:16-89` |
| [`SessionStatusMark`](threads/threadSessions.ts.md#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: `state` decides its look, `label` says what exactly goes on. | `src/frontend/features/threads/threadSessions.ts:27-30` |
| [`SkillBlock`](threads/skillText.ts.md#interface-SkillBlock) | interface | ×1 | ×1 |  | `src/frontend/features/threads/skillText.ts:3-8` |
| [`ThreadActions`](threads/useThread.ts.md#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:20-33` |
| [`TimeLeft`](threads/WorkspaceProgress.tsx.md#interface-TimeLeft) | function | ×1 | ×1 | The time left, kept current; nothing while unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:123-126` |
| [`UiPartItem`](threads/renderers.ts.md#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:7` |
| [`compactAfterTurn`](threads/useThreadFollowUps.ts.md#interface-compactAfterTurn) | function | ×1 | ×1 | Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting. | `src/frontend/features/threads/useThreadFollowUps.ts:210-228` |
| [`heldSessionStanding`](threads/sessionStandings.ts.md#interface-heldSessionStanding) | function | ×1 | ×1 | Tells the status of a session from what is already held; reads nothing itself. | `src/frontend/features/threads/sessionStandings.ts:36-45` |
| [`isJustStoppedByUser`](threads/ownInterrupts.ts.md#interface-isJustStoppedByUser) | function | ×1 | ×1 |  | `src/frontend/features/threads/ownInterrupts.ts:12-14` |
| [`isPasskeyRequest`](threads/PasskeyApproval.tsx.md#interface-isPasskeyRequest) | constant | ×1 | ×1 |  | `src/frontend/features/threads/PasskeyApproval.tsx:14` |
| [`isSessionInside`](threads/sessionCheckouts.ts.md#interface-isSessionInside) | function | ×1 | ×1 | Whether the checkout of `row`, or its cwd without one, lies inside `directory`. | `src/frontend/features/threads/sessionCheckouts.ts:72-74` |
| [`isWorkspaceEnded`](threads/threadWorkspace.ts.md#interface-isWorkspaceEnded) | function | ×1 | ×1 | Landed or released: the session works in the repository's main checkout until its next change. | `src/frontend/features/threads/threadWorkspace.ts:48-50` |
| [`mergeFailure`](threads/mergeSteps.ts.md#interface-mergeFailure) | function | ×1 | ×1 | Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it. | `src/frontend/features/threads/mergeSteps.ts:96-103` |
| [`offeredActions`](threads/threadWorkspace.ts.md#interface-offeredActions) | function | ×1 | ×2 | The actions the factory accepts now. | `src/frontend/features/threads/threadWorkspace.ts:119-124` |
| [`overallShare`](threads/WorkspaceProgress.tsx.md#interface-overallShare) | function | ×1 | ×1 | The share done of all gates, 0 to 1. Each weighs its usual time, or all the same while one is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:41-47` |
| [`passkeyRequestTitle`](threads/PasskeyApproval.tsx.md#interface-passkeyRequestTitle) | constant | ×1 | ×1 |  | `src/frontend/features/threads/PasskeyApproval.tsx:16-17` |
| [`piSessionCheckout`](threads/sessionCheckouts.ts.md#interface-piSessionCheckout) | function | ×1 | ×1 | The top folder of the checkout or worktree a session works in, its cwd outside of any. | `src/frontend/features/threads/sessionCheckouts.ts:50-55` |
| [`piSessionWorktree`](threads/sessionCheckouts.ts.md#interface-piSessionWorktree) | function | ×1 | ×1 | The worktree a session ran in, null in the checkout itself and in a numbered worktree of the factory. | `src/frontend/features/threads/sessionCheckouts.ts:44-47` |
| [`piSessionsInside`](threads/sessionCheckouts.ts.md#interface-piSessionsInside) | function | ×1 | ×1 |  | `src/frontend/features/threads/sessionCheckouts.ts:76-78` |
| [`readSupervisedWork`](threads/useSupervisedWork.ts.md#interface-readSupervisedWork) | function | ×1 | ×1 | The factory work of `thread`, read anew; none when the read fails. | `src/frontend/features/threads/useSupervisedWork.ts:42-46` |
| [`renderHarnessItem`](threads/renderers.ts.md#interface-renderHarnessItem) | function | ×1 | ×1 | `item` as its renderer draws it, `fallback()` without one. | `src/frontend/features/threads/renderers.ts:31-34` |
| [`renderUiPart`](threads/renderers.ts.md#interface-renderUiPart) | function | ×1 | ×1 | `part` as its renderer draws it, `fallback()` without one. | `src/frontend/features/threads/renderers.ts:42-45` |
| [`sessionGroupMark`](threads/threadSessions.ts.md#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses`, null when none has one. What is done and read needs no sign on a group. | `src/frontend/features/threads/threadSessions.ts:83-86` |
| [`timeLeftMs`](threads/WorkspaceProgress.tsx.md#interface-timeLeftMs) | function | ×1 | ×1 | The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:50-55` |
| [`useFailedCompaction`](threads/useThreadFollowUps.ts.md#interface-useFailedCompaction) | function | ×1 | ×1 | Why the last `compactAfterTurn` of the thread failed, undefined when it did not. | `src/frontend/features/threads/useThreadFollowUps.ts:231-234` |
| [`useHarnesses`](threads/threadLists.ts.md#interface-useHarnesses) | function | ×1 | ×1 | Every harness, empty until read. | `src/frontend/features/threads/threadLists.ts:8-10` |
| [`useNowUntil`](threads/threadSessions.ts.md#interface-useNowUntil) | function | ×1 | ×1 | The current time in ms, updated when the earliest of `untils` still ahead passes. | `src/frontend/features/threads/threadSessions.ts:94-103` |
| [`useSupervisedWorkReads`](threads/useSupervisedWork.ts.md#interface-useSupervisedWorkReads) | function | ×1 | ×1 | Keeps the factory work of `rows` current for the `held` functions, while the page is visible. | `src/frontend/features/threads/useSupervisedWork.ts:56-60` |
| [`useThreadCommands`](threads/useThreadCommands.ts.md#interface-useThreadCommands) | function | ×1 | ×1 |  | `src/frontend/features/threads/useThreadCommands.ts:27-51` |
| [`useThreadShell`](threads/useThreadShell.ts.md#interface-useThreadShell) | function | ×1 | ×1 | Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message. | `src/frontend/features/threads/useThreadShell.ts:6-10` |
| [`useThreadUsage`](threads/threadUsage.ts.md#interface-useThreadUsage) | function | ×1 | ×1 | The thread's sums, kept current while mounted; null until read. | `src/frontend/features/threads/threadUsage.ts:7-14` |
| [`useUnmergedThreads`](threads/threadWorkspace.ts.md#interface-useUnmergedThreads) | function | ×1 | ×1 | The threads whose workspace holds work not merged yet, kept current while the page is visible. | `src/frontend/features/threads/threadWorkspace.ts:34-38` |
| [`useWatchedThreadWorkspace`](threads/threadWorkspace.ts.md#interface-useWatchedThreadWorkspace) | function | ×1 | ×1 | Keeps the thread's workspace current while the caller is mounted and in view. | `src/frontend/features/threads/threadWorkspace.ts:19-28` |

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:90-95` · function · ×17 files · ×70 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes.

`select` answers a field of the state or a primitive derived from it, never a new object.

**`usePiRepositories`** · `src/frontend/features/threads/sessionCheckouts.ts:19-21` · function · ×13 files · ×15 uses

```ts
export function usePiRepositories(): PiRepository[]
```

The host's checkouts, empty until read.

**`piSessionRepository`** · `src/frontend/features/threads/sessionCheckouts.ts:24-33` · function · ×11 files · ×13 uses

```ts
export function piSessionRepository(session: { cwd: string }, repositories: readonly PiRepository[]): PiRepository | undefined
```

The checkout a session ran in, itself or in one of its worktrees; the deepest one, so `~` never shadows `~/git/x`.

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:14-18` · function · ×11 files · ×13 uses

```ts
export function useSessionRows(): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of every session, newest first, kept live.

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:12-16` · function · ×7 files · ×8 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed.

**`piSessionFolder`** · `src/frontend/features/threads/sessionCheckouts.ts:58-61` · function · ×6 files · ×7 uses

```ts
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:59-80` · function · ×5 files · ×5 uses

```ts
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null
```

The dot of a session at `now`, null while idle, read and cold.

- Waves the session started count like its own work, but hide no failure of the session
- Subagents still at work hide no failure either
- A warm prompt cache makes going on cheap

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:13-16` · function · ×4 files · ×5 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; isSettled: boolean }
```

Every harness with the state of the read; `isSettled` once it answered or failed.

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:106-109` · function · ×4 files · ×4 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

**`isSessionNamed`** · `src/frontend/features/threads/threadSessions.ts:21-24` · function · ×3 files · ×3 uses

```ts
export function isSessionNamed(row: SessionRow, query: string): boolean
```

Whether every word of `query` stands in the title or folder of `row`, ignoring case.

**`usePiRepositoriesRead`** · `src/frontend/features/threads/sessionCheckouts.ts:13-16` · function · ×3 files · ×3 uses

```ts
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The host's checkouts, empty until read; `isSettled` once a read answered or failed.

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:110-114` · function · ×3 files · ×3 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The status of every row by its key, kept current while the page is visible.

**`AnnouncedThread`** · `src/frontend/features/threads/threadStart.tsx:26-35` · function · ×2 files · ×2 uses

```tsx
export function AnnouncedThread({ thread }: { thread: NewThread | null })
```

Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing.
A component of its own, so that a switch of tabs does not render the start view.

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:6` · type · ×2 files · ×2 uses

```ts
export type HarnessItem
```

**`PendingMessages`** · `src/frontend/features/threads/PendingMessages.tsx:26-90` · function · ×2 files · ×2 uses

```tsx
export function PendingMessages({ threadId, held = [], onEdit, touch = false }: PendingMessagesProps)
```

**`WorkspaceSteps`** · `src/frontend/features/threads/WorkspaceSteps.tsx:36-84` · function · ×2 files · ×2 uses

```tsx
export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps)
```

**`newThreadOf`** · `src/frontend/features/threads/threadStart.tsx:18-20` · function · ×2 files · ×2 uses

```tsx
export function newThreadOf({ cwd, agent, model, branch }: ThreadStart): NewThread
```

**`piSessionPlace`** · `src/frontend/features/threads/sessionCheckouts.ts:64-69` · function · ×2 files · ×2 uses

```ts
export function piSessionPlace(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

Where a session ran, as a list names it: its checkout and named worktree, else its folder.

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:26-28` · function · ×2 files · ×2 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:37-39` · function · ×2 files · ×6 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render the app's own output of `tool` with `render`, in place of an earlier registration.

**`splitSkill`** · `src/frontend/features/threads/skillText.ts:12-15` · function · ×2 files · ×4 uses

```ts
export function splitSkill(text: string): { skill?: SkillBlock; text: string }
```

**`startBranchOf`** · `src/frontend/features/threads/useThreadBranches.ts:15-18` · function · ×2 files · ×4 uses

```ts
export function startBranchOf(branches: ThreadBranches | null | undefined, picked: string | null): string | null
```

The branch to start from: the picked one while it is still offered, else the current one.

**`typedPrompt`** · `src/frontend/features/threads/skillText.ts:18-21` · function · ×2 files · ×3 uses

```ts
export function typedPrompt(sent: string): string
```

A sent prompt as the user typed it, a loaded skill as `$name`.

**`unmergedWarning`** · `src/frontend/features/threads/threadWorkspace.ts:41-45` · function · ×2 files · ×3 uses

```ts
export async function unmergedWarning(threadId: string, title: string, action: "archive" | "delete"): Promise<string | null>
```

What to tell the user before the thread is archived or deleted, null without unmerged work.

**`useFollowedStandings`** · `src/frontend/features/threads/sessionStandings.ts:20-27` · function · ×2 files · ×2 uses

```ts
export function useFollowedStandings(rows: readonly SessionRow[]): SessionStandings
```

Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of tab.

**`useSessionStandings`** · `src/frontend/features/threads/sessionStandings.ts:30-33` · function · ×2 files · ×2 uses

```ts
export function useSessionStandings(rows: readonly SessionRow[]): SessionStandings
```

Tells the status of each of `rows`, kept current.

**`useThreadBranches`** · `src/frontend/features/threads/useThreadBranches.ts:9-12` · function · ×2 files · ×2 uses

```ts
export function useThreadBranches(cwd: string | null): { branches: ThreadBranches | null | undefined; readAgain: () => void }
```

Branches change behind an open screen: after a refused start, `readAgain`.

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:115-122` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

What the thread's harness can do, empty until known. Features gate on it, never on a harness name.

**`useThreadConfiguration`** · `src/frontend/features/threads/useThread.ts:15-18` · function · ×2 files · ×2 uses

```ts
export function useThreadConfiguration(threadId: ThreadId | null)
```

The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read.

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:237-245` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups, shared by every view of the thread.

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:20-83` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

**`useWholeTranscript`** · `src/frontend/features/threads/useThread.ts:100-104` · function · ×2 files · ×2 uses

```ts
export function useWholeTranscript(threadId: string, isShown = true): boolean
```

Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing.

**`workspaceJob`** · `src/frontend/features/threads/threadWorkspace.ts:53-57` · function · ×2 files · ×2 uses

```ts
export function workspaceJob({ state, follow_up: followUp }: ThreadWorkspace): WorkspaceJob | null
```

The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn.

**`workspaceStatus`** · `src/frontend/features/threads/threadWorkspace.ts:98-108` · function · ×2 files · ×2 uses

```ts
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus
```

The one thing the user must know first.

**`workspaceSteps`** · `src/frontend/features/threads/mergeSteps.ts:108-127` · function · ×2 files · ×2 uses

```ts
export function workspaceSteps(workspace: ThreadWorkspace, isAgentWorking: boolean): WorkspaceStep[]
```

Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited.

**`ACTION_LABELS`** · `src/frontend/features/threads/threadWorkspace.ts:73` · constant · ×1 files · ×1 uses

```ts
export const ACTION_LABELS: Record<WorkspaceAction, string>
```

**`ACTION_REQUESTS`** · `src/frontend/features/threads/threadWorkspace.ts:68-71` · constant · ×1 files · ×2 uses

```ts
export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>>
```

**`GateProgress`** · `src/frontend/features/threads/WorkspaceProgress.tsx:8` · type · ×1 files · ×1 uses

```tsx
export type GateProgress
```

**`PasskeyApproval`** · `src/frontend/features/threads/PasskeyApproval.tsx:19-47` · function · ×1 files · ×1 uses

```tsx
export function PasskeyApproval({ request, isBusy, onApprove, onDecline, primaryClassName, quietClassName }: {
  request: OpenSecretRequest
  isBusy: boolean
  onApprove: (approval: PasskeyApprovalAnswer) => void
  onDecline: () => void
  primaryClassName: string
  quietClassName: string
})
```

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:16-89` · function · ×1 files · ×1 uses

```tsx
export function SecretRequestCard({ request, onAnswer, onApprove, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onApprove: (approval: PasskeyApprovalAnswer) => Promise<void>
  onDecline: () => Promise<void>
})
```

**`SessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:27-30` · interface · ×1 files · ×1 uses

```ts
export interface SessionStatusMark
```

A session's dot: `state` decides its look, `label` says what exactly goes on.

**`SkillBlock`** · `src/frontend/features/threads/skillText.ts:3-8` · interface · ×1 files · ×1 uses

```ts
export interface SkillBlock
```

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:20-33` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

**`TimeLeft`** · `src/frontend/features/threads/WorkspaceProgress.tsx:123-126` · function · ×1 files · ×1 uses

```tsx
export function TimeLeft({ progress }: { progress: GateProgress })
```

The time left, kept current; nothing while unknown.

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:7` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

**`compactAfterTurn`** · `src/frontend/features/threads/useThreadFollowUps.ts:210-228` · function · ×1 files · ×1 uses

```ts
export function compactAfterTurn(threadId: string, instructions: string): void
```

Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting.

**`heldSessionStanding`** · `src/frontend/features/threads/sessionStandings.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function heldSessionStanding(): (row: SessionRow) => SessionStatus
```

Tells the status of a session from what is already held; reads nothing itself.

**`isJustStoppedByUser`** · `src/frontend/features/threads/ownInterrupts.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function isJustStoppedByUser(threadId: string): boolean
```

**`isPasskeyRequest`** · `src/frontend/features/threads/PasskeyApproval.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const isPasskeyRequest
```

**`isSessionInside`** · `src/frontend/features/threads/sessionCheckouts.ts:72-74` · function · ×1 files · ×1 uses

```ts
export function isSessionInside(row: SessionRow, repository: PiRepository | undefined, directory: string): boolean
```

Whether the checkout of `row`, or its cwd without one, lies inside `directory`.

**`isWorkspaceEnded`** · `src/frontend/features/threads/threadWorkspace.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function isWorkspaceEnded({ state }: ThreadWorkspace): boolean
```

Landed or released: the session works in the repository's main checkout until its next change.

**`mergeFailure`** · `src/frontend/features/threads/mergeSteps.ts:96-103` · function · ×1 files · ×1 uses

```ts
export function mergeFailure({ state, last_land: landing, follow_up: followUp, conflict }: ThreadWorkspace): string | null
```

Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it.

**`offeredActions`** · `src/frontend/features/threads/threadWorkspace.ts:119-124` · function · ×1 files · ×2 uses

```ts
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[]
```

The actions the factory accepts now.

**`overallShare`** · `src/frontend/features/threads/WorkspaceProgress.tsx:41-47` · function · ×1 files · ×1 uses

```tsx
export function overallShare(progress: GateProgress, now: number): number
```

The share done of all gates, 0 to 1. Each weighs its usual time, or all the same while one is unknown.

**`passkeyRequestTitle`** · `src/frontend/features/threads/PasskeyApproval.tsx:16-17` · constant · ×1 files · ×1 uses

```tsx
export const passkeyRequestTitle
```

**`piSessionCheckout`** · `src/frontend/features/threads/sessionCheckouts.ts:50-55` · function · ×1 files · ×1 uses

```ts
export function piSessionCheckout(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The top folder of the checkout or worktree a session works in, its cwd outside of any.

**`piSessionWorktree`** · `src/frontend/features/threads/sessionCheckouts.ts:44-47` · function · ×1 files · ×1 uses

```ts
export function piSessionWorktree(session: { cwd: string }, repository: PiRepository | undefined): string | null
```

The worktree a session ran in, null in the checkout itself and in a numbered worktree of the factory.

**`piSessionsInside`** · `src/frontend/features/threads/sessionCheckouts.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function piSessionsInside(rows: readonly SessionRow[], directory: string, repositories: readonly PiRepository[]): SessionRow[]
```

**`readSupervisedWork`** · `src/frontend/features/threads/useSupervisedWork.ts:42-46` · function · ×1 files · ×1 uses

```ts
export async function readSupervisedWork(thread: ThreadSummary): Promise<FactoryWork | undefined>
```

The factory work of `thread`, read anew; none when the read fails.

**`renderHarnessItem`** · `src/frontend/features/threads/renderers.ts:31-34` · function · ×1 files · ×1 uses

```ts
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode
```

`item` as its renderer draws it, `fallback()` without one.

**`renderUiPart`** · `src/frontend/features/threads/renderers.ts:42-45` · function · ×1 files · ×1 uses

```ts
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode
```

`part` as its renderer draws it, `fallback()` without one.

**`sessionGroupMark`** · `src/frontend/features/threads/threadSessions.ts:83-86` · function · ×1 files · ×1 uses

```ts
export function sessionGroupMark(statuses: readonly MarkedStatus[]): SessionStatusMark | null
```

The most pressing mark of `statuses`, null when none has one. What is done and read needs no sign on a group.

**`timeLeftMs`** · `src/frontend/features/threads/WorkspaceProgress.tsx:50-55` · function · ×1 files · ×1 uses

```tsx
export function timeLeftMs(progress: GateProgress, now: number): number | null
```

The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown.

**`useFailedCompaction`** · `src/frontend/features/threads/useThreadFollowUps.ts:231-234` · function · ×1 files · ×1 uses

```ts
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void]
```

Why the last `compactAfterTurn` of the thread failed, undefined when it did not.

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness, empty until read.

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:94-103` · function · ×1 files · ×1 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time in ms, updated when the earliest of `untils` still ahead passes.

**`useSupervisedWorkReads`** · `src/frontend/features/threads/useSupervisedWork.ts:56-60` · function · ×1 files · ×1 uses

```ts
export function useSupervisedWorkReads(rows: readonly SessionRow[]): void
```

Keeps the factory work of `rows` current for the `held` functions, while the page is visible.

**`useThreadCommands`** · `src/frontend/features/threads/useThreadCommands.ts:27-51` · function · ×1 files · ×1 uses

```ts
export function useThreadCommands(threadId: ThreadId): ThreadCommands
```

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:6-10` · function · ×1 files · ×1 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message.

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:7-14` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(threadId: string): { usage: ThreadUsage | null; cacheHitRate: number | null }
```

The thread's sums, kept current while mounted; null until read.

**`useUnmergedThreads`** · `src/frontend/features/threads/threadWorkspace.ts:34-38` · function · ×1 files · ×1 uses

```ts
export function useUnmergedThreads(): ReadonlySet<string>
```

The threads whose workspace holds work not merged yet, kept current while the page is visible.

**`useWatchedThreadWorkspace`** · `src/frontend/features/threads/threadWorkspace.ts:19-28` · function · ×1 files · ×1 uses

```ts
export function useWatchedThreadWorkspace(threadId: string): void
```

Keeps the thread's workspace current while the caller is mounted and in view.
