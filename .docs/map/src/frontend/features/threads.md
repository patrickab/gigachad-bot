# `src/frontend/features/threads`

Gives desktop and phone views the live state of agent threads and the actions a user can take on them.

An agent thread is a conversation with a coding agent, run by one of several harnesses (agent programs). This directory holds what the desktop and phone views of a thread share, so that both follow the same rules: status dots, the checkout and folder a session belongs to, starting a new session with its model and branch, what a typed message and a notice's button do, what of a sent message the user typed and what the app added to it, workspace state with the steps and progress of its review and merge, which sessions have factory waves at work, waiting messages, requests for secrets or passkeys, and what the performance records count of a thread. It also holds what is shown or told about the work around a thread: its subagents and factory agents, factory notices, plots, the preview of its workspace, the group a session falls into, and the system notifications about sessions. Some parts the desktop alone uses, such as usage sums and the check of what a harness can do.

A view that reads a thread's conversation, usage or secret requests here holds the thread live while it is mounted; workspace state is polled instead, and status dots follow the session lists. Actions on a thread go to the backend as requests, and what they change comes back as live events on the thread; removing turns also reads the thread again, because the engine announces no removed items. A stop also answers the messages that were waiting, for the message box; when its request fails, the thread is read again to find those that were lost. A thread's slash commands are read only when a view asks, because reading them starts the thread's harness process. While a start view's message holds text, the backend is told which session is about to start, so that it is prepared before the message is sent (`threadStart.tsx`).

What a thread's message box or a diff review sends to it goes through `useThreadFollowUps.ts`, which starts a turn while none runs and else steers or queues, so that messages the agent has not read yet normally wait in the engine's own queue. A message the engine refused because the engine must be replaced first, and a new turn's message that got no answer, are held in the browser instead. While a held message waits, a new prompt is held behind it, and once sending a held one failed, every later message is. Held messages go out one per ended turn, also after the user switches tabs. Their texts, and that of a prompt on its way, are stored on the device, so that after a page reload they are sent once a view of the thread opens, without their images; messages without text are lost, as is a compaction waiting for a turn to end. Each carries a key of its own that the engine takes only once, so one whose send got no answer is simply sent again.

## Boundaries

- Of other features imports only the factory's `panel/`, and other features import it only where the lint rules list the pair (`src/frontend/eslint.config.mjs`)
- Optional controls of a thread follow its harness's capabilities, not its name (`useThread.ts`)
- Features that draw special transcript items register their renderers here; the registration runs only if something imports the feature's module

## Where to change

- Add a user action on a thread, such as another way to remove turns: `src/frontend/features/threads/useThread.ts`
- Change what a session's status dot means or which one a group shows: `src/frontend/features/threads/threadSessions.ts`
- Change which group a session falls into, or when a system notification is sent and what it says: `src/frontend/features/threads/inboxGroups.ts`, `src/frontend/features/threads/notificationRules.ts`
- Change how a thread's working subagents and factory agents are listed: `src/frontend/features/threads/ThreadAgents.tsx`, `src/frontend/features/threads/ThreadSubagents.tsx`
- Change which model a new session starts on, on desktop and phone: `src/frontend/features/threads/threadStart.tsx`
- Change when a message is held in the browser, repeated or taken back: `src/frontend/features/threads/useThreadFollowUps.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`FactoryNoticeRows.tsx`](threads/FactoryNoticeRows.tsx.md)   | The row of factory notices that arrived together: one line, opening to each notice's facts, reason and text. A merged… |
| [`PasskeyApproval.tsx`](threads/PasskeyApproval.tsx.md)       | What the user answers when an agent wants to use the passkey of a site or to register one of its own there. |
| [`PendingMessages.tsx`](threads/PendingMessages.tsx.md)       | The list of messages an agent has not read yet, shown above the message box, each to edit, remove or send now. |
| [`PreviewBody.tsx`](threads/PreviewBody.tsx.md)               | Shows a thread workspace's preview: its frame once it runs, else its state with a start button and what went wrong.… |
| [`SecretRequestCard.tsx`](threads/SecretRequestCard.tsx.md)   | The card in which a user answers or declines an agent's request for a secret such as a password or token. |
| [`ThreadAgents.tsx`](threads/ThreadAgents.tsx.md)             | The agents working for a thread, its subagents and its factory agents, as one list: behind a count in the top bar while… |
| [`ThreadPlot.tsx`](threads/ThreadPlot.tsx.md)                 | Draws a plot an agent showed with `show_plot` in the transcript, under its title. |
| [`ThreadSubagents.tsx`](threads/ThreadSubagents.tsx.md)       | The report or error of a subagent a thread started. |
| [`WorkspaceProgress.tsx`](threads/WorkspaceProgress.tsx.md)   | Shows how far a workspace's merge or full run is: the share done, the time left and the list of checks. |
| [`WorkspaceSteps.tsx`](threads/WorkspaceSteps.tsx.md)         | Draws a workspace's review, fix, merge and full-run steps as an expandable chain, on desktop and phone |
| [`composerAction.ts`](threads/composerAction.ts.md)           | What a message typed to an agent thread means (prompt, shell command, `/compact`), and why a view refuses a command. |
| [`composerTyping.ts`](threads/composerTyping.ts.md)           | Whether the user is writing a message right now: he typed a moment ago and the message is not sent yet. |
| [`holdInPlace.ts`](threads/holdInPlace.ts.md)                 | Keeps a transcript row at its place on screen while it opens or closes. |
| [`inboxGroups.ts`](threads/inboxGroups.ts.md)                 | What a session needs from the user, for the sidebar's inbox and the phone's list: its group; for the inbox also the… |
| [`mergeSteps.ts`](threads/mergeSteps.ts.md)                   | Turns a workspace's record into the steps to its target: review and fix rounds, merge and full run |
| [`noticeAction.ts`](threads/noticeAction.ts.md)               | What the button of a thread's live notice does: run a command of the thread, or open a page in a new browser tab. |
| [`notificationRules.ts`](threads/notificationRules.ts.md)     | The rules of the system notifications: what counts as news of a session, when it is sent and how it is worded. Pure,… |
| [`notifications.ts`](threads/notifications.ts.md)             | System notifications when a session of the user needs him or finished its work (rules in `notificationRules.ts`). The… |
| [`ownInterrupts.ts`](threads/ownInterrupts.ts.md)             | Which sessions the user just stopped in this app: the thread list cannot tell a stopped run from a finished one. |
| [`piModels.ts`](threads/piModels.ts.md)                       | Translates between the names of one model: the harness's, Pi's `provider` and `id`, and the catalog's selectors. |
| [`previewPick.ts`](threads/previewPick.ts.md)                 | Pointing at an element of the preview: asks the picker script the preview gate adds to a framed page… |
| [`recordedContent.ts`](threads/recordedContent.ts.md)         | What the performance records count of a thread: its messages, the user's newest one and whether the model answered it.… |
| [`renderers.ts`](threads/renderers.ts.md)                     | The registry through which features add their own rendering for special items in an agent thread's transcript. |
| [`sessionCheckouts.ts`](threads/sessionCheckouts.ts.md)       | Decides which checkout, folder and worktree an agent session is shown under, on desktop and phone. |
| [`sessionNews.ts`](threads/sessionNews.ts.md)                 | Watches the user's sessions, also while the page is hidden, and tells what became of their runs and merges. |
| [`sessionStandings.ts`](threads/sessionStandings.ts.md)       | The whole status of sessions, with the review or merge of their work and the waves they started: what every session… |
| [`skillText.ts`](threads/skillText.ts.md)                     | Separates what the user typed in a sent agent message from the skill text and notices the app added to it. |
| [`threadLists.ts`](threads/threadLists.ts.md)                 | Gives components the catalogue of agent engines and their models. |
| [`threadSessions.ts`](threads/threadSessions.ts.md)           | Gives components the live session list, each session's status dot and the match of a search by title and folder. |
| [`threadStart.tsx`](threads/threadStart.tsx.md)               | Starting an agent session from the desktop's or the phone's start view: the model it starts on, the thread to create,… |
| [`threadUsage.ts`](threads/threadUsage.ts.md)                 | Gives components an agent thread's token and cost totals, kept current while the thread is shown. |
| [`threadWorkspace.ts`](threads/threadWorkspace.ts.md)         | Gives components the state of an agent thread's workspace, its status label and actions, and the unmerged threads. |
| [`useSupervisedWork.ts`](threads/useSupervisedWork.ts.md)     | Tells the session inbox which supervising sessions have factory waves building, reviewing or merging. |
| [`useThread.ts`](threads/useThread.ts.md)                     | Connects a view to one agent thread: its live transcript and status, and the actions a user can take on it. |
| [`useThreadBranches.ts`](threads/useThreadBranches.ts.md)     | Gives the start screen the git branches a new agent session in a folder can start from. |
| [`useThreadCommands.ts`](threads/useThreadCommands.ts.md)     | Reads the slash commands an agent thread offers, only once they are asked for. |
| [`useThreadFollowUps.ts`](threads/useThreadFollowUps.ts.md)   | Sends a view's message or holds it in the browser, and sends held ones one by one as the agent's turns end. |
| [`useThreadSecrets.ts`](threads/useThreadSecrets.ts.md)       | Keeps the list of secrets an agent thread is asking for and sends the user's answers. |
| [`useThreadShell.ts`](threads/useThreadShell.ts.md)           | Runs a shell command the user typed with `!` or `!!` in an agent thread's folder. |
| [`useThreadSubagents.ts`](threads/useThreadSubagents.ts.md)   | Gives components the subagents an agent thread started, ended ones included, kept current while the list is shown. |
| [`useThreadWork.ts`](threads/useThreadWork.ts.md)             | The factory work of an agent thread, merged over every id it may be recorded under. |
| [`useWorkspacePreview.ts`](threads/useWorkspacePreview.ts.md) | The preview of a thread's workspace: reading it, keeping it running while the user looks at it, starting and stopping… |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/factory/panel/`](factory/panel.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../lib/factory-answers.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/mobile/`](mobile.md)
- [`src/frontend/features/mobile/factory/`](mobile/factory.md)
- [`src/frontend/features/mobile/new/`](mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/pi/factory/`](pi/factory.md)
- [`src/frontend/features/pi/findings/`](pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](pi/repo-map.md)
- [`src/frontend/features/schedules/`](schedules.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](threads/useThread.ts.md#interface-useThreadSelector) | function | ×15 | ×63 | Hold `threadId` live while mounted and re-render only when what `select` picks of its state changes. | `src/frontend/features/threads/useThread.ts:111-116` |
| [`usePiRepositories`](threads/sessionCheckouts.ts.md#interface-usePiRepositories) | function | ×13 | ×15 | The host's checkouts, empty until read. | `src/frontend/features/threads/sessionCheckouts.ts:19-21` |
| [`piSessionRepository`](threads/sessionCheckouts.ts.md#interface-piSessionRepository) | function | ×11 | ×13 | The checkout a session ran in, itself or in one of its worktrees; the deepest one, so `~` never shadows `~/git/x`. | `src/frontend/features/threads/sessionCheckouts.ts:24-33` |
| [`useSessionRows`](threads/threadSessions.ts.md#interface-useSessionRows) | function | ×10 | ×12 | The rows of every session, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:14-18` |
| [`piSessionFolder`](threads/sessionCheckouts.ts.md#interface-piSessionFolder) | function | ×6 | ×8 | The folder a session is shown under: the main checkout for one in a worktree, else its cwd. | `src/frontend/features/threads/sessionCheckouts.ts:58-61` |
| [`useThreadWork`](threads/useThreadWork.ts.md#interface-useThreadWork) | function | ×6 | ×6 |  | `src/frontend/features/threads/useThreadWork.ts:80-108` |
| [`useThreadWorkspaceState`](threads/threadWorkspace.ts.md#interface-useThreadWorkspaceState) | function | ×6 | ×6 | The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed. | `src/frontend/features/threads/threadWorkspace.ts:12-16` |
| [`imageRefusal`](threads/composerAction.ts.md#interface-imageRefusal) | function | ×4 | ×4 | Why a send with images was refused; `what` names the command that has no place for them. | `src/frontend/features/threads/composerAction.ts:27-29` |
| [`sessionStatusMark`](threads/threadSessions.ts.md#interface-sessionStatusMark) | function | ×4 | ×4 | The dot of a session at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:59-80` |
| [`useHarnessCatalog`](threads/threadLists.ts.md#interface-useHarnessCatalog) | function | ×4 | ×5 | Every harness with the state of the read; `isSettled` once it answered or failed. | `src/frontend/features/threads/threadLists.ts:13-16` |
| [`useThreadActions`](threads/useThread.ts.md#interface-useThreadActions) | function | ×4 | ×4 |  | `src/frontend/features/threads/useThread.ts:127-130` |
| [`useThreadFollowUps`](threads/useThreadFollowUps.ts.md#interface-useThreadFollowUps) | function | ×4 | ×4 | The thread's held follow-ups, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:370-379` |
| [`PreviewBody`](threads/PreviewBody.tsx.md#interface-PreviewBody) | function | ×3 | ×3 |  | `src/frontend/features/threads/PreviewBody.tsx:118-126` |
| [`actionName`](threads/composerAction.ts.md#interface-actionName) | function | ×3 | ×3 | What a refusal calls `action`. | `src/frontend/features/threads/composerAction.ts:32-34` |
| [`composerAction`](threads/composerAction.ts.md#interface-composerAction) | function | ×3 | ×3 | The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell. | `src/frontend/features/threads/composerAction.ts:14-24` |
| [`isSessionNamed`](threads/threadSessions.ts.md#interface-isSessionNamed) | function | ×3 | ×3 | Whether every word of `query` stands in the title or folder of `row`, ignoring case. | `src/frontend/features/threads/threadSessions.ts:21-24` |
| [`selectMessageCount`](threads/recordedContent.ts.md#interface-selectMessageCount) | constant | ×3 | ×3 |  | `src/frontend/features/threads/recordedContent.ts:5-6` |
| [`splitPrompt`](threads/skillText.ts.md#interface-splitPrompt) | function | ×3 | ×5 |  | `src/frontend/features/threads/skillText.ts:23-29` |
| [`usePiRepositoriesRead`](threads/sessionCheckouts.ts.md#interface-usePiRepositoriesRead) | function | ×3 | ×3 | The host's checkouts, empty until read; `isSettled` once a read answered or failed. | `src/frontend/features/threads/sessionCheckouts.ts:13-16` |
| [`useWatchedStandings`](threads/sessionStandings.ts.md#interface-useWatchedStandings) | function | ×3 | ×3 | Like `useSessionStandings`, for a page without the sidebar's inbox: it also keeps the reviews and merges of `rows`… | `src/frontend/features/threads/sessionStandings.ts:44-50` |
| [`AnnouncedThread`](threads/threadStart.tsx.md#interface-AnnouncedThread) | function | ×2 | ×2 | Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing. A component… | `src/frontend/features/threads/threadStart.tsx:86-95` |
| [`HarnessItem`](threads/renderers.ts.md#interface-HarnessItem) | type | ×2 | ×2 |  | `src/frontend/features/threads/renderers.ts:6` |
| [`LOST_IMAGES_NOTICE`](threads/useThread.ts.md#interface-LOST_IMAGES_NOTICE) | constant | ×2 | ×2 | Shown with the messages of `lost`: the browser's copy of a waiting message does not tell whether it had images. | `src/frontend/features/threads/useThread.ts:51` |
| [`PendingMessages`](threads/PendingMessages.tsx.md#interface-PendingMessages) | function | ×2 | ×2 |  | `src/frontend/features/threads/PendingMessages.tsx:26-90` |
| [`SHELL_REFUSAL`](threads/composerAction.ts.md#interface-SHELL_REFUSAL) | constant | ×2 | ×2 |  | `src/frontend/features/threads/composerAction.ts:11` |
| [`SkillBlock`](threads/skillText.ts.md#interface-SkillBlock) | interface | ×2 | ×2 |  | `src/frontend/features/threads/skillText.ts:4-9` |
| [`ThreadPlot`](threads/ThreadPlot.tsx.md#interface-ThreadPlot) | function | ×2 | ×2 |  | `src/frontend/features/threads/ThreadPlot.tsx:18-28` |
| [`WaveSummary`](threads/FactoryNoticeRows.tsx.md#interface-WaveSummary) | function | ×2 | ×2 | `title` names the wave where no row above does. | `src/frontend/features/threads/FactoryNoticeRows.tsx:14-21` |
| [`WorkspaceSteps`](threads/WorkspaceSteps.tsx.md#interface-WorkspaceSteps) | function | ×2 | ×2 |  | `src/frontend/features/threads/WorkspaceSteps.tsx:36-84` |
| [`compactAfterTurn`](threads/useThreadFollowUps.ts.md#interface-compactAfterTurn) | function | ×2 | ×2 | Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting. | `src/frontend/features/threads/useThreadFollowUps.ts:343-361` |
| [`inboxGroup`](threads/inboxGroups.ts.md#interface-inboxGroup) | function | ×2 | ×3 | - Reviews, merges, waves and subagents run without the user, so they count as running | `src/frontend/features/threads/inboxGroups.ts:17-23` |
| [`isFramed`](threads/PreviewBody.tsx.md#interface-isFramed) | function | ×2 | ×2 |  | `src/frontend/features/threads/PreviewBody.tsx:61-63` |
| [`modelCandidates`](threads/threadStart.tsx.md#interface-modelCandidates) | function | ×2 | ×2 |  | `src/frontend/features/threads/threadStart.tsx:45-51` |
| [`modelToSend`](threads/threadStart.tsx.md#interface-modelToSend) | function | ×2 | ×2 | The model to send, null to leave it to the backend. Before the defaults are read a picked agent counts as setting its… | `src/frontend/features/threads/threadStart.tsx:59-62` |
| [`modelToShow`](threads/threadStart.tsx.md#interface-modelToShow) | function | ×2 | ×2 | The model the session will run on, null while that is unknown. | `src/frontend/features/threads/threadStart.tsx:65-68` |
| [`needsDefaults`](threads/threadStart.tsx.md#interface-needsDefaults) | function | ×2 | ×4 | Whether the model to send is open until the defaults are read: they tell if the project or the agent sets one. | `src/frontend/features/threads/threadStart.tsx:54-56` |
| [`newThreadOf`](threads/threadStart.tsx.md#interface-newThreadOf) | function | ×2 | ×2 |  | `src/frontend/features/threads/threadStart.tsx:78-80` |
| [`piSessionPlace`](threads/sessionCheckouts.ts.md#interface-piSessionPlace) | function | ×2 | ×2 | Where a session ran, as a list names it: its checkout and named worktree, else its folder. | `src/frontend/features/threads/sessionCheckouts.ts:64-69` |
| [`registerItemRenderer`](threads/renderers.ts.md#interface-registerItemRenderer) | function | ×2 | ×2 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:26-28` |
| [`registerUiPartRenderer`](threads/renderers.ts.md#interface-registerUiPartRenderer) | function | ×2 | ×6 | Render the app's own output of `tool` with `render`, in place of an earlier registration. | `src/frontend/features/threads/renderers.ts:37-39` |
| [`returnedPrompt`](threads/skillText.ts.md#interface-returnedPrompt) | function | ×2 | ×3 | A message that comes back to the message box unsent: as typed, with its notices last, as no other copy would reach the… | `src/frontend/features/threads/skillText.ts:44-46` |
| [`runNoticeAction`](threads/noticeAction.ts.md#interface-runNoticeAction) | function | ×2 | ×2 |  | `src/frontend/features/threads/noticeAction.ts:4-7` |
| [`selectHasOutput`](threads/recordedContent.ts.md#interface-selectHasOutput) | function | ×2 | ×2 | Whether the model answered anything after the newest question. | `src/frontend/features/threads/recordedContent.ts:21-25` |
| [`selectOwnMessage`](threads/recordedContent.ts.md#interface-selectOwnMessage) | constant | ×2 | ×2 | The user's newest message, also one the agent has not read yet. | `src/frontend/features/threads/recordedContent.ts:13` |
| [`selectQuestion`](threads/recordedContent.ts.md#interface-selectQuestion) | constant | ×2 | ×2 | The newest message of the user that the agent has read. | `src/frontend/features/threads/recordedContent.ts:9-10` |
| [`startBranchOf`](threads/useThreadBranches.ts.md#interface-startBranchOf) | function | ×2 | ×4 | The branch to start from: the picked one while it is still offered, else the current one. | `src/frontend/features/threads/useThreadBranches.ts:15-18` |
| [`unmergedWarning`](threads/threadWorkspace.ts.md#interface-unmergedWarning) | function | ×2 | ×3 | What to tell the user before the thread is archived or deleted, null without unmerged work. | `src/frontend/features/threads/threadWorkspace.ts:59-65` |
| [`useFailedCompaction`](threads/useThreadFollowUps.ts.md#interface-useFailedCompaction) | function | ×2 | ×2 | Why the last `compactAfterTurn` of the thread failed, undefined when it did not. | `src/frontend/features/threads/useThreadFollowUps.ts:364-367` |
| [`useFollowedStandings`](threads/sessionStandings.ts.md#interface-useFollowedStandings) | function | ×2 | ×2 | Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of… | `src/frontend/features/threads/sessionStandings.ts:20-27` |
| [`usePreviewControl`](threads/useWorkspacePreview.ts.md#interface-usePreviewControl) | function | ×2 | ×2 |  | `src/frontend/features/threads/useWorkspacePreview.ts:88-160` |
| [`useThreadBranches`](threads/useThreadBranches.ts.md#interface-useThreadBranches) | function | ×2 | ×2 | Branches change behind an open screen: after a refused start, `readAgain`. | `src/frontend/features/threads/useThreadBranches.ts:9-12` |
| [`useThreadCapabilities`](threads/useThread.ts.md#interface-useThreadCapabilities) | function | ×2 | ×2 | What the thread's harness can do, empty until known. Features gate on it, never on a harness name. | `src/frontend/features/threads/useThread.ts:136-143` |
| [`useThreadConfiguration`](threads/useThread.ts.md#interface-useThreadConfiguration) | function | ×2 | ×2 | The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read. | `src/frontend/features/threads/useThread.ts:16-19` |
| [`useThreadSecrets`](threads/useThreadSecrets.ts.md#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:23-64` |
| [`useThreadSessionIds`](threads/useThreadWork.ts.md#interface-useThreadSessionIds) | function | ×2 | ×2 | The harness's own id first. | `src/frontend/features/threads/useThreadWork.ts:75-78` |
| [`useThreadShell`](threads/useThreadShell.ts.md#interface-useThreadShell) | function | ×2 | ×2 | Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message. | `src/frontend/features/threads/useThreadShell.ts:6-10` |
| [`useWholeTranscript`](threads/useThread.ts.md#interface-useWholeTranscript) | function | ×2 | ×2 | Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing. | `src/frontend/features/threads/useThread.ts:121-125` |
| [`useWorkspacePreview`](threads/useWorkspacePreview.ts.md#interface-useWorkspacePreview) | function | ×2 | ×5 | The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why… | `src/frontend/features/threads/useWorkspacePreview.ts:163-172` |
| [`workspaceStatus`](threads/threadWorkspace.ts.md#interface-workspaceStatus) | function | ×2 | ×2 | The one thing the user must know first. | `src/frontend/features/threads/threadWorkspace.ts:126-136` |
| [`workspaceSteps`](threads/mergeSteps.ts.md#interface-workspaceSteps) | function | ×2 | ×2 | Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited. | `src/frontend/features/threads/mergeSteps.ts:105-124` |
| [`ACTION_LABELS`](threads/threadWorkspace.ts.md#interface-ACTION_LABELS) | constant | ×1 | ×1 |  | `src/frontend/features/threads/threadWorkspace.ts:98` |
| [`ACTION_REQUESTS`](threads/threadWorkspace.ts.md#interface-ACTION_REQUESTS) | constant | ×1 | ×2 |  | `src/frontend/features/threads/threadWorkspace.ts:93-96` |
| [`AgentList`](threads/ThreadAgents.tsx.md#interface-AgentList) | function | ×1 | ×1 | Newest first per kind; the finished ones in one fold, which is open once nothing else is listed. | `src/frontend/features/threads/ThreadAgents.tsx:211-246` |
| [`AgentsBehindCost`](threads/ThreadAgents.tsx.md#interface-AgentsBehindCost) | function | ×1 | ×2 | The composer's cost (`children`, read out as `label`): a press lists the thread's agents, if it has any. | `src/frontend/features/threads/ThreadAgents.tsx:170-190` |
| [`AgentsPopover`](threads/ThreadAgents.tsx.md#interface-AgentsPopover) | function | ×1 | ×2 | How many agents work; a press lists all of the thread's. Nothing while none works, unless the list is open. | `src/frontend/features/threads/ThreadAgents.tsx:144-167` |
| [`Centered`](threads/PreviewBody.tsx.md#interface-Centered) | function | ×1 | ×2 |  | `src/frontend/features/threads/PreviewBody.tsx:37-39` |
| [`CommandAction`](threads/composerAction.ts.md#interface-CommandAction) | type | ×1 | ×1 |  | `src/frontend/features/threads/composerAction.ts:9` |
| [`ComposerAction`](threads/composerAction.ts.md#interface-ComposerAction) | type | ×1 | ×3 | `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]`… | `src/frontend/features/threads/composerAction.ts:4-7` |
| [`FactoryAgents`](threads/ThreadAgents.tsx.md#interface-FactoryAgents) | type | ×1 | ×2 | What the list needs of a thread's factory work. | `src/frontend/features/threads/ThreadAgents.tsx:62` |
| [`FactoryNoticeBody`](threads/FactoryNoticeRows.tsx.md#interface-FactoryNoticeBody) | function | ×1 | ×1 | What a notice says beyond its title and a merged wave's summary. | `src/frontend/features/threads/FactoryNoticeRows.tsx:30-41` |
| [`FactoryNoticeRows`](threads/FactoryNoticeRows.tsx.md#interface-FactoryNoticeRows) | function | ×1 | ×1 |  | `src/frontend/features/threads/FactoryNoticeRows.tsx:66-88` |
| [`GateProgress`](threads/WorkspaceProgress.tsx.md#interface-GateProgress) | type | ×1 | ×1 |  | `src/frontend/features/threads/WorkspaceProgress.tsx:8` |
| [`INBOX_GROUPS`](threads/inboxGroups.ts.md#interface-INBOX_GROUPS) | constant | ×1 | ×2 |  | `src/frontend/features/threads/inboxGroups.ts:10` |
| [`InboxArrangement`](threads/inboxGroups.ts.md#interface-InboxArrangement) | type | ×1 | ×3 | The sessions of each group, by key and in order. | `src/frontend/features/threads/inboxGroups.ts:32` |
| [`InboxGroup`](threads/inboxGroups.ts.md#interface-InboxGroup) | type | ×1 | ×3 |  | `src/frontend/features/threads/inboxGroups.ts:11` |
| [`ModelCandidates`](threads/threadStart.tsx.md#interface-ModelCandidates) | interface | ×1 | ×1 |  | `src/frontend/features/threads/threadStart.tsx:23-28` |
| [`PasskeyApproval`](threads/PasskeyApproval.tsx.md#interface-PasskeyApproval) | function | ×1 | ×1 |  | `src/frontend/features/threads/PasskeyApproval.tsx:19-47` |
| [`PiModel`](threads/piModels.ts.md#interface-PiModel) | interface | ×1 | ×3 |  | `src/frontend/features/threads/piModels.ts:5` |
| [`PickRequest`](threads/previewPick.ts.md#interface-PickRequest) | interface | ×1 | ×1 |  | `src/frontend/features/threads/previewPick.ts:24-28` |
| [`PickedElement`](threads/previewPick.ts.md#interface-PickedElement) | type | ×1 | ×1 |  | `src/frontend/features/threads/previewPick.ts:22` |
| [`PreviewActions`](threads/PreviewBody.tsx.md#interface-PreviewActions) | interface | ×1 | ×3 |  | `src/frontend/features/threads/PreviewBody.tsx:21-30` |
| [`PreviewControl`](threads/useWorkspacePreview.ts.md#interface-PreviewControl) | interface | ×1 | ×5 |  | `src/frontend/features/threads/useWorkspacePreview.ts:73-86` |
| [`PreviewProps`](threads/PreviewBody.tsx.md#interface-PreviewProps) | interface | ×1 | ×1 |  | `src/frontend/features/threads/PreviewBody.tsx:32-35` |
| [`SecretRequestCard`](threads/SecretRequestCard.tsx.md#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:16-89` |
| [`SessionStatusMark`](threads/threadSessions.ts.md#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: `state` decides its look, `label` says what exactly goes on. | `src/frontend/features/threads/threadSessions.ts:27-30` |
| [`ThreadActions`](threads/useThread.ts.md#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:21-36` |
| [`ThreadWork`](threads/useThreadWork.ts.md#interface-ThreadWork) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThreadWork.ts:10-28` |
| [`TimeLeft`](threads/WorkspaceProgress.tsx.md#interface-TimeLeft) | function | ×1 | ×1 | The time left, kept current; nothing while unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:123-126` |
| [`UiPartItem`](threads/renderers.ts.md#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:7` |
| [`WaveSummaries`](threads/FactoryNoticeRows.tsx.md#interface-WaveSummaries) | function | ×1 | ×1 | The merged waves' summaries among `notices`, for below their row. | `src/frontend/features/threads/FactoryNoticeRows.tsx:24-27` |
| [`arrangeInbox`](threads/inboxGroups.ts.md#interface-arrangeInbox) | function | ×1 | ×2 | Sorts `rows` into the groups, keeping their order within each. | `src/frontend/features/threads/inboxGroups.ts:39-52` |
| [`editedPrompt`](threads/skillText.ts.md#interface-editedPrompt) | function | ×1 | ×1 | `sent` with `text` in place of what the user typed. | `src/frontend/features/threads/skillText.ts:32-35` |
| [`followUpSender`](threads/useThreadFollowUps.ts.md#interface-followUpSender) | function | ×1 | ×1 | The thread's `send`, for a caller that shows nothing of what is held. | `src/frontend/features/threads/useThreadFollowUps.ts:327-329` |
| [`hasMergeToFollow`](threads/sessionStandings.ts.md#interface-hasMergeToFollow) | function | ×1 | ×1 | Whether the session's workspace has a review or merge to follow: only unmerged work has one. A held one counts until… | `src/frontend/features/threads/sessionStandings.ts:39-41` |
| [`heldSessionStanding`](threads/sessionStandings.ts.md#interface-heldSessionStanding) | function | ×1 | ×1 | Tells the status of a session from what is already held; reads nothing itself. | `src/frontend/features/threads/sessionStandings.ts:53-62` |
| [`holdInPlace`](threads/holdInPlace.ts.md#interface-holdInPlace) | function | ×1 | ×1 | Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by… | `src/frontend/features/threads/holdInPlace.ts:9-27` |
| [`isInboxDue`](threads/inboxGroups.ts.md#interface-isInboxDue) | function | ×1 | ×2 |  | `src/frontend/features/threads/inboxGroups.ts:25-29` |
| [`isPasskeyRequest`](threads/PasskeyApproval.tsx.md#interface-isPasskeyRequest) | constant | ×1 | ×1 |  | `src/frontend/features/threads/PasskeyApproval.tsx:14` |
| [`isSessionInside`](threads/sessionCheckouts.ts.md#interface-isSessionInside) | function | ×1 | ×1 | Whether the checkout of `row`, or its cwd without one, lies inside `directory`. | `src/frontend/features/threads/sessionCheckouts.ts:72-74` |
| [`isWorkspaceEnded`](threads/threadWorkspace.ts.md#interface-isWorkspaceEnded) | function | ×1 | ×1 | Landed or released: the session works in the repository's main checkout until its next change. | `src/frontend/features/threads/threadWorkspace.ts:73-75` |
| [`launchModelIn`](threads/threadStart.tsx.md#interface-launchModelIn) | function | ×1 | ×1 | The stored model for new sessions, null when its harness is no longer offered. | `src/frontend/features/threads/threadStart.tsx:31-34` |
| [`listedSubagents`](threads/ThreadAgents.tsx.md#interface-listedSubagents) | function | ×1 | ×1 |  | `src/frontend/features/threads/ThreadAgents.tsx:66-77` |
| [`offeredActions`](threads/threadWorkspace.ts.md#interface-offeredActions) | function | ×1 | ×2 | The actions the factory accepts now. | `src/frontend/features/threads/threadWorkspace.ts:147-152` |
| [`overallShare`](threads/WorkspaceProgress.tsx.md#interface-overallShare) | function | ×1 | ×1 | The share done of all gates, 0 to 1. Each weighs its usual time, or all the same while one is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:41-47` |
| [`passkeyRequestTitle`](threads/PasskeyApproval.tsx.md#interface-passkeyRequestTitle) | constant | ×1 | ×1 |  | `src/frontend/features/threads/PasskeyApproval.tsx:16-17` |
| [`piGatewayId`](threads/piModels.ts.md#interface-piGatewayId) | function | ×1 | ×2 | The gateway's `&lt;provider>/&lt;id>` of a Pi model. The `id` of a model of provider `gateway` is that already: `gateway` +… | `src/frontend/features/threads/piModels.ts:18-20` |
| [`piModelFor`](threads/piModels.ts.md#interface-piModelFor) | function | ×1 | ×1 | The model a catalog selector names, preferring the session's own provider to `gateway`. | `src/frontend/features/threads/piModels.ts:23-27` |
| [`piModelOf`](threads/piModels.ts.md#interface-piModelOf) | function | ×1 | ×1 | Splits Pi's `&lt;provider>/&lt;id>` slug at its first slash; a model without one belongs to the harness. | `src/frontend/features/threads/piModels.ts:8-12` |
| [`piSessionCheckout`](threads/sessionCheckouts.ts.md#interface-piSessionCheckout) | function | ×1 | ×1 | The top folder of the checkout or worktree a session works in, its cwd outside of any. | `src/frontend/features/threads/sessionCheckouts.ts:50-55` |
| [`piSessionWorktree`](threads/sessionCheckouts.ts.md#interface-piSessionWorktree) | function | ×1 | ×1 | The worktree a session ran in, null in the checkout itself and in a numbered worktree of the factory. | `src/frontend/features/threads/sessionCheckouts.ts:44-47` |
| [`piSessionsInside`](threads/sessionCheckouts.ts.md#interface-piSessionsInside) | function | ×1 | ×1 |  | `src/frontend/features/threads/sessionCheckouts.ts:76-78` |
| [`pickedElementChip`](threads/previewPick.ts.md#interface-pickedElementChip) | function | ×1 | ×1 | The chip that stands for `element` in the composer, and what the agent reads in its place. | `src/frontend/features/threads/previewPick.ts:60-73` |
| [`previewPageUrl`](threads/useWorkspacePreview.ts.md#interface-previewPageUrl) | function | ×1 | ×2 | The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another… | `src/frontend/features/threads/useWorkspacePreview.ts:61-71` |
| [`renderHarnessItem`](threads/renderers.ts.md#interface-renderHarnessItem) | function | ×1 | ×1 | `item` as its renderer draws it, `fallback()` without one. | `src/frontend/features/threads/renderers.ts:31-34` |
| [`renderUiPart`](threads/renderers.ts.md#interface-renderUiPart) | function | ×1 | ×1 | `part` as its renderer draws it, `fallback()` without one. | `src/frontend/features/threads/renderers.ts:42-45` |
| [`sessionGroupMark`](threads/threadSessions.ts.md#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses`, null when none has one. What is done and read needs no sign on a group. | `src/frontend/features/threads/threadSessions.ts:83-86` |
| [`startPiNotifications`](threads/notifications.ts.md#interface-startPiNotifications) | function | ×1 | ×1 | Notify about the user's sessions; returns the stop. | `src/frontend/features/threads/notifications.ts:23-91` |
| [`timeLeftMs`](threads/WorkspaceProgress.tsx.md#interface-timeLeftMs) | function | ×1 | ×1 | The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown. | `src/frontend/features/threads/WorkspaceProgress.tsx:50-55` |
| [`typedPrompt`](threads/skillText.ts.md#interface-typedPrompt) | function | ×1 | ×1 | A sent prompt as the user typed it, a loaded skill as `$name`. | `src/frontend/features/threads/skillText.ts:38-41` |
| [`useDataReplacement`](threads/PreviewBody.tsx.md#interface-useDataReplacement) | function | ×1 | ×1 | Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`. | `src/frontend/features/threads/PreviewBody.tsx:46-59` |
| [`useHarnesses`](threads/threadLists.ts.md#interface-useHarnesses) | function | ×1 | ×1 | Every harness, empty until read. | `src/frontend/features/threads/threadLists.ts:8-10` |
| [`useInboxSessions`](threads/inboxGroups.ts.md#interface-useInboxSessions) | function | ×1 | ×1 | Every session with its status, merges and factory work included. | `src/frontend/features/threads/inboxGroups.ts:55-60` |
| [`useNowUntil`](threads/threadSessions.ts.md#interface-useNowUntil) | function | ×1 | ×1 | The current time in ms, updated when the earliest of `untils` still ahead passes. | `src/frontend/features/threads/threadSessions.ts:94-103` |
| [`useSessionStandings`](threads/sessionStandings.ts.md#interface-useSessionStandings) | function | ×1 | ×1 | Tells the status of each of `rows`, kept current. | `src/frontend/features/threads/sessionStandings.ts:30-33` |
| [`useSupervisedWorkReads`](threads/useSupervisedWork.ts.md#interface-useSupervisedWorkReads) | function | ×1 | ×1 | Keeps the factory work of `rows` current for the `held` functions, while the page is visible. | `src/frontend/features/threads/useSupervisedWork.ts:56-60` |
| [`useThreadCommands`](threads/useThreadCommands.ts.md#interface-useThreadCommands) | function | ×1 | ×1 |  | `src/frontend/features/threads/useThreadCommands.ts:27-51` |
| [`useThreadSubagents`](threads/useThreadSubagents.ts.md#interface-useThreadSubagents) | function | ×1 | ×1 | Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works. | `src/frontend/features/threads/useThreadSubagents.ts:33-48` |
| [`useThreadUsage`](threads/threadUsage.ts.md#interface-useThreadUsage) | function | ×1 | ×1 | The thread's sums, kept current while mounted; null until read. | `src/frontend/features/threads/threadUsage.ts:7-14` |
| [`useWatchedThreadWorkspaces`](threads/threadWorkspace.ts.md#interface-useWatchedThreadWorkspaces) | function | ×1 | ×1 | Keeps the workspaces of `threadIds` current while the caller is mounted and in view. | `src/frontend/features/threads/threadWorkspace.ts:19-46` |
| [`workspaceJob`](threads/threadWorkspace.ts.md#interface-workspaceJob) | function | ×1 | ×1 | The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn. | `src/frontend/features/threads/threadWorkspace.ts:78-82` |

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:111-116` · function · ×15 files · ×63 uses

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

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:14-18` · function · ×10 files · ×12 uses

```ts
export function useSessionRows(): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of every session, newest first, kept live.

**`piSessionFolder`** · `src/frontend/features/threads/sessionCheckouts.ts:58-61` · function · ×6 files · ×8 uses

```ts
export function piSessionFolder(session: { cwd: string }, repositories: readonly PiRepository[]): string
```

The folder a session is shown under: the main checkout for one in a worktree, else its cwd.

**`useThreadWork`** · `src/frontend/features/threads/useThreadWork.ts:80-108` · function · ×6 files · ×6 uses

```ts
export function useThreadWork(threadId: string): ThreadWork
```

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:12-16` · function · ×6 files · ×6 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, kept current while in view; null until read, `error` when the first read failed.

**`imageRefusal`** · `src/frontend/features/threads/composerAction.ts:27-29` · function · ×4 files · ×4 uses

```ts
export function imageRefusal(what: string): string
```

Why a send with images was refused; `what` names the command that has no place for them.

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:59-80` · function · ×4 files · ×4 uses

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

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:127-130` · function · ×4 files · ×4 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:370-379` · function · ×4 files · ×4 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups, shared by every view of the thread.

**`PreviewBody`** · `src/frontend/features/threads/PreviewBody.tsx:118-126` · function · ×3 files · ×3 uses

```tsx
export function PreviewBody(props: PreviewBodyProps)
```

**`actionName`** · `src/frontend/features/threads/composerAction.ts:32-34` · function · ×3 files · ×3 uses

```ts
export function actionName(action: CommandAction): string
```

What a refusal calls `action`.

**`composerAction`** · `src/frontend/features/threads/composerAction.ts:14-24` · function · ×3 files · ×3 uses

```ts
export function composerAction(typed: string, message: string): ComposerAction
```

The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell.

**`isSessionNamed`** · `src/frontend/features/threads/threadSessions.ts:21-24` · function · ×3 files · ×3 uses

```ts
export function isSessionNamed(row: SessionRow, query: string): boolean
```

Whether every word of `query` stands in the title or folder of `row`, ignoring case.

**`selectMessageCount`** · `src/frontend/features/threads/recordedContent.ts:5-6` · constant · ×3 files · ×3 uses

```ts
export const selectMessageCount
```

**`splitPrompt`** · `src/frontend/features/threads/skillText.ts:23-29` · function · ×3 files · ×5 uses

```ts
export function splitPrompt(sent: string): SplitPrompt
```

**`usePiRepositoriesRead`** · `src/frontend/features/threads/sessionCheckouts.ts:13-16` · function · ×3 files · ×3 uses

```ts
export function usePiRepositoriesRead(): { repositories: PiRepository[]; isSettled: boolean }
```

The host's checkouts, empty until read; `isSettled` once a read answered or failed.

**`useWatchedStandings`** · `src/frontend/features/threads/sessionStandings.ts:44-50` · function · ×3 files · ×3 uses

```ts
export function useWatchedStandings(rows: readonly SessionRow[]): SessionStandings
```

Like `useSessionStandings`, for a page without the sidebar's inbox: it also keeps the reviews and merges of `rows` current.

**`AnnouncedThread`** · `src/frontend/features/threads/threadStart.tsx:86-95` · function · ×2 files · ×2 uses

```tsx
export function AnnouncedThread({ thread }: { thread: NewThread | null })
```

Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing.
A component of its own, so that a switch of tabs does not render the start view.

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:6` · type · ×2 files · ×2 uses

```ts
export type HarnessItem
```

**`LOST_IMAGES_NOTICE`** · `src/frontend/features/threads/useThread.ts:51` · constant · ×2 files · ×2 uses

```ts
export const LOST_IMAGES_NOTICE
```

Shown with the messages of `lost`: the browser's copy of a waiting message does not tell whether it had images.

**`PendingMessages`** · `src/frontend/features/threads/PendingMessages.tsx:26-90` · function · ×2 files · ×2 uses

```tsx
export function PendingMessages({ threadId, held = [], onEdit, touch = false }: PendingMessagesProps)
```

**`SHELL_REFUSAL`** · `src/frontend/features/threads/composerAction.ts:11` · constant · ×2 files · ×2 uses

```ts
export const SHELL_REFUSAL
```

**`SkillBlock`** · `src/frontend/features/threads/skillText.ts:4-9` · interface · ×2 files · ×2 uses

```ts
export interface SkillBlock
```

**`ThreadPlot`** · `src/frontend/features/threads/ThreadPlot.tsx:18-28` · function · ×2 files · ×2 uses

```tsx
export function ThreadPlot({ threadId, callId, title }: { threadId: string; callId: string; title: string })
```

**`WaveSummary`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:14-21` · function · ×2 files · ×2 uses

```tsx
export function WaveSummary({ title, text }: { title?: string; text: string })
```

`title` names the wave where no row above does.

**`WorkspaceSteps`** · `src/frontend/features/threads/WorkspaceSteps.tsx:36-84` · function · ×2 files · ×2 uses

```tsx
export function WorkspaceSteps({ threadId, workspace, isAgentWorking, onRetry, isRetrying, onOpenFixTask }: WorkspaceStepsProps)
```

**`compactAfterTurn`** · `src/frontend/features/threads/useThreadFollowUps.ts:343-361` · function · ×2 files · ×2 uses

```ts
export function compactAfterTurn(threadId: string, instructions: string): void
```

Compact the thread once no turn is in progress, as compacting aborts one. A later call replaces one still waiting.

**`inboxGroup`** · `src/frontend/features/threads/inboxGroups.ts:17-23` · function · ×2 files · ×3 uses

```ts
export function inboxGroup(status: SessionStatus, pinned: boolean): InboxGroup
```

- Reviews, merges, waves and subagents run without the user, so they count as running
- Finished work is done until it is read, however old, then recent

**`isFramed`** · `src/frontend/features/threads/PreviewBody.tsx:61-63` · function · ×2 files · ×2 uses

```tsx
export function isFramed(preview: WorkspacePreview): boolean
```

**`modelCandidates`** · `src/frontend/features/threads/threadStart.tsx:45-51` · function · ×2 files · ×2 uses

```tsx
export function modelCandidates(harnesses: Harness[], { picked, launchModel, chat, lastModel }: ModelSources): ModelCandidates
```

**`modelToSend`** · `src/frontend/features/threads/threadStart.tsx:59-62` · function · ×2 files · ×2 uses

```tsx
export function modelToSend({ chosen, lastUsed }: ModelCandidates, defaults: ThreadDefaults | undefined, isAgentPicked: boolean): ModelRef | null
```

The model to send, null to leave it to the backend. Before the defaults are read a picked agent counts as setting its own.

**`modelToShow`** · `src/frontend/features/threads/threadStart.tsx:65-68` · function · ×2 files · ×2 uses

```tsx
export function modelToShow(candidates: ModelCandidates, defaults: ThreadDefaults | undefined, isAgentPicked: boolean): ModelRef | null
```

The model the session will run on, null while that is unknown.

**`needsDefaults`** · `src/frontend/features/threads/threadStart.tsx:54-56` · function · ×2 files · ×4 uses

```tsx
export function needsDefaults({ chosen, lastUsed }: ModelCandidates): boolean
```

Whether the model to send is open until the defaults are read: they tell if the project or the agent sets one.

**`newThreadOf`** · `src/frontend/features/threads/threadStart.tsx:78-80` · function · ×2 files · ×2 uses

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

**`returnedPrompt`** · `src/frontend/features/threads/skillText.ts:44-46` · function · ×2 files · ×3 uses

```ts
export function returnedPrompt(sent: string): string
```

A message that comes back to the message box unsent: as typed, with its notices last, as no other copy would reach the agent.

**`runNoticeAction`** · `src/frontend/features/threads/noticeAction.ts:4-7` · function · ×2 files · ×2 uses

```ts
export function runNoticeAction(action: NoticeAction, runCommand: (name: string, args: string) => void): void
```

**`selectHasOutput`** · `src/frontend/features/threads/recordedContent.ts:21-25` · function · ×2 files · ×2 uses

```ts
export function selectHasOutput({ thread: { transcript: { items, streaming } } }: LiveThreadState): boolean
```

Whether the model answered anything after the newest question.

**`selectOwnMessage`** · `src/frontend/features/threads/recordedContent.ts:13` · constant · ×2 files · ×2 uses

```ts
export const selectOwnMessage
```

The user's newest message, also one the agent has not read yet.

**`selectQuestion`** · `src/frontend/features/threads/recordedContent.ts:9-10` · constant · ×2 files · ×2 uses

```ts
export const selectQuestion
```

The newest message of the user that the agent has read.

**`startBranchOf`** · `src/frontend/features/threads/useThreadBranches.ts:15-18` · function · ×2 files · ×4 uses

```ts
export function startBranchOf(branches: ThreadBranches | null | undefined, picked: string | null): string | null
```

The branch to start from: the picked one while it is still offered, else the current one.

**`unmergedWarning`** · `src/frontend/features/threads/threadWorkspace.ts:59-65` · function · ×2 files · ×3 uses

```ts
export async function unmergedWarning(threadId: string, title: string, action: "archive" | "delete"): Promise<string | null>
```

What to tell the user before the thread is archived or deleted, null without unmerged work.

**`useFailedCompaction`** · `src/frontend/features/threads/useThreadFollowUps.ts:364-367` · function · ×2 files · ×2 uses

```ts
export function useFailedCompaction(threadId: string): [reason: unknown, forget: () => void]
```

Why the last `compactAfterTurn` of the thread failed, undefined when it did not.

**`useFollowedStandings`** · `src/frontend/features/threads/sessionStandings.ts:20-27` · function · ×2 files · ×2 uses

```ts
export function useFollowedStandings(rows: readonly SessionRow[]): SessionStandings
```

Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of tab.

**`usePreviewControl`** · `src/frontend/features/threads/useWorkspacePreview.ts:88-160` · function · ×2 files · ×2 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

**`useThreadBranches`** · `src/frontend/features/threads/useThreadBranches.ts:9-12` · function · ×2 files · ×2 uses

```ts
export function useThreadBranches(cwd: string | null): { branches: ThreadBranches | null | undefined; readAgain: () => void }
```

Branches change behind an open screen: after a refused start, `readAgain`.

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:136-143` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

What the thread's harness can do, empty until known. Features gate on it, never on a harness name.

**`useThreadConfiguration`** · `src/frontend/features/threads/useThread.ts:16-19` · function · ×2 files · ×2 uses

```ts
export function useThreadConfiguration(threadId: ThreadId | null)
```

The thread's configuration, not kept live: read on mount and by `readAgain`, undefined until read.

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:23-64` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

**`useThreadSessionIds`** · `src/frontend/features/threads/useThreadWork.ts:75-78` · function · ×2 files · ×2 uses

```ts
export function useThreadSessionIds(threadId: string): string[]
```

The harness's own id first.

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:6-10` · function · ×2 files · ×2 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message.

**`useWholeTranscript`** · `src/frontend/features/threads/useThread.ts:121-125` · function · ×2 files · ×2 uses

```ts
export function useWholeTranscript(threadId: string, isShown = true): boolean
```

Load the rest of the transcript in the background while `isShown`; answers whether some of it is still missing.

**`useWorkspacePreview`** · `src/frontend/features/threads/useWorkspacePreview.ts:163-172` · function · ×2 files · ×5 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.

**`workspaceStatus`** · `src/frontend/features/threads/threadWorkspace.ts:126-136` · function · ×2 files · ×2 uses

```ts
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus
```

The one thing the user must know first.

**`workspaceSteps`** · `src/frontend/features/threads/mergeSteps.ts:105-124` · function · ×2 files · ×2 uses

```ts
export function workspaceSteps(workspace: ThreadWorkspace, isAgentWorking: boolean): WorkspaceStep[]
```

Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited.

**`ACTION_LABELS`** · `src/frontend/features/threads/threadWorkspace.ts:98` · constant · ×1 files · ×1 uses

```ts
export const ACTION_LABELS: Record<WorkspaceAction, string>
```

**`ACTION_REQUESTS`** · `src/frontend/features/threads/threadWorkspace.ts:93-96` · constant · ×1 files · ×2 uses

```ts
export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>>
```

**`AgentList`** · `src/frontend/features/threads/ThreadAgents.tsx:211-246` · function · ×1 files · ×1 uses

```tsx
export function AgentList({ agents, onOpenFactoryAgent }: { agents: readonly ListedAgent[]; onOpenFactoryAgent?: ((id: string) => void) | null })
```

Newest first per kind; the finished ones in one fold, which is open once nothing else is listed.

**`AgentsBehindCost`** · `src/frontend/features/threads/ThreadAgents.tsx:170-190` · function · ×1 files · ×2 uses

```tsx
export function AgentsBehindCost({ threadId, factory = NO_FACTORY, label, children }: ThreadAgentsProps & { label: string; children: ReactNode })
```

The composer's cost (`children`, read out as `label`): a press lists the thread's agents, if it has any.

**`AgentsPopover`** · `src/frontend/features/threads/ThreadAgents.tsx:144-167` · function · ×1 files · ×2 uses

```tsx
export function AgentsPopover({ threadId, factory = NO_FACTORY }: ThreadAgentsProps)
```

How many agents work; a press lists all of the thread's. Nothing while none works, unless the list is open.

**`Centered`** · `src/frontend/features/threads/PreviewBody.tsx:37-39` · function · ×1 files · ×2 uses

```tsx
export function Centered({ children }: { children: ReactNode })
```

**`CommandAction`** · `src/frontend/features/threads/composerAction.ts:9` · type · ×1 files · ×1 uses

```ts
export type CommandAction
```

**`ComposerAction`** · `src/frontend/features/threads/composerAction.ts:4-7` · type · ×1 files · ×3 uses

```ts
export type ComposerAction
```

`!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]` compacts it, anything else is a prompt.

**`FactoryAgents`** · `src/frontend/features/threads/ThreadAgents.tsx:62` · type · ×1 files · ×2 uses

```tsx
export type FactoryAgents
```

What the list needs of a thread's factory work.

**`FactoryNoticeBody`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:30-41` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice })
```

What a notice says beyond its title and a merged wave's summary.

**`FactoryNoticeRows`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:66-88` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeRows({ notices }: { notices: readonly FactoryNotice[] })
```

**`GateProgress`** · `src/frontend/features/threads/WorkspaceProgress.tsx:8` · type · ×1 files · ×1 uses

```tsx
export type GateProgress
```

**`INBOX_GROUPS`** · `src/frontend/features/threads/inboxGroups.ts:10` · constant · ×1 files · ×2 uses

```ts
export const INBOX_GROUPS
```

**`InboxArrangement`** · `src/frontend/features/threads/inboxGroups.ts:32` · type · ×1 files · ×3 uses

```ts
export type InboxArrangement
```

The sessions of each group, by key and in order.

**`InboxGroup`** · `src/frontend/features/threads/inboxGroups.ts:11` · type · ×1 files · ×3 uses

```ts
export type InboxGroup
```

**`ModelCandidates`** · `src/frontend/features/threads/threadStart.tsx:23-28` · interface · ×1 files · ×1 uses

```tsx
export interface ModelCandidates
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

**`PiModel`** · `src/frontend/features/threads/piModels.ts:5` · interface · ×1 files · ×3 uses

```ts
export interface PiModel
```

**`PickRequest`** · `src/frontend/features/threads/previewPick.ts:24-28` · interface · ×1 files · ×1 uses

```ts
export interface PickRequest
```

**`PickedElement`** · `src/frontend/features/threads/previewPick.ts:22` · type · ×1 files · ×1 uses

```ts
export type PickedElement
```

**`PreviewActions`** · `src/frontend/features/threads/PreviewBody.tsx:21-30` · interface · ×1 files · ×3 uses

```tsx
export interface PreviewActions extends PreviewStart
```

**`PreviewControl`** · `src/frontend/features/threads/useWorkspacePreview.ts:73-86` · interface · ×1 files · ×5 uses

```ts
export interface PreviewControl extends PreviewStart
```

**`PreviewProps`** · `src/frontend/features/threads/PreviewBody.tsx:32-35` · interface · ×1 files · ×1 uses

```tsx
export interface PreviewProps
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

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:21-36` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

**`ThreadWork`** · `src/frontend/features/threads/useThreadWork.ts:10-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadWork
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

**`WaveSummaries`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function WaveSummaries({ notices }: { notices: readonly FactoryNotice[] })
```

The merged waves' summaries among `notices`, for below their row.

**`arrangeInbox`** · `src/frontend/features/threads/inboxGroups.ts:39-52` · function · ×1 files · ×2 uses

```ts
export function arrangeInbox(rows: readonly SessionRow[], groupOf: (row: SessionRow) => InboxGroup, held: InboxArrangement | null = null): InboxArrangement
```

Sorts `rows` into the groups, keeping their order within each.

With `held`, an arrangement the user points at, nothing moves: its rows stay where they are, and new ones follow at the end.

**`editedPrompt`** · `src/frontend/features/threads/skillText.ts:32-35` · function · ×1 files · ×1 uses

```ts
export function editedPrompt(sent: string, text: string): string
```

`sent` with `text` in place of what the user typed.

**`followUpSender`** · `src/frontend/features/threads/useThreadFollowUps.ts:327-329` · function · ×1 files · ×1 uses

```ts
export function followUpSender(threadId: string): HeldFollowUps["send"]
```

The thread's `send`, for a caller that shows nothing of what is held.

**`hasMergeToFollow`** · `src/frontend/features/threads/sessionStandings.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function hasMergeToFollow(status: SessionStatus, isUnmerged: boolean): boolean
```

Whether the session's workspace has a review or merge to follow: only unmerged work has one.
A held one counts until its end is read, because merged work can leave the unmerged threads before that.

**`heldSessionStanding`** · `src/frontend/features/threads/sessionStandings.ts:53-62` · function · ×1 files · ×1 uses

```ts
export function heldSessionStanding(): (row: SessionRow) => SessionStatus
```

Tells the status of a session from what is already held; reads nothing itself.

**`holdInPlace`** · `src/frontend/features/threads/holdInPlace.ts:9-27` · function · ×1 files · ×1 uses

```ts
export function holdInPlace(element: HTMLElement)
```

Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
frame until the layout settles; a wheel, touch or key of the reader ends it.

**`isInboxDue`** · `src/frontend/features/threads/inboxGroups.ts:25-29` · function · ×1 files · ×2 uses

```ts
export function isInboxDue(row: SessionRow, status: SessionStatus, isUnmerged: boolean, now: number): boolean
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

**`isWorkspaceEnded`** · `src/frontend/features/threads/threadWorkspace.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function isWorkspaceEnded({ state }: ThreadWorkspace): boolean
```

Landed or released: the session works in the repository's main checkout until its next change.

**`launchModelIn`** · `src/frontend/features/threads/threadStart.tsx:31-34` · function · ×1 files · ×1 uses

```tsx
export function launchModelIn(harnesses: Harness[], stored: UserSettings["launch_model"]): ModelRef | null
```

The stored model for new sessions, null when its harness is no longer offered.

**`listedSubagents`** · `src/frontend/features/threads/ThreadAgents.tsx:66-77` · function · ×1 files · ×1 uses

```tsx
export function listedSubagents(threadId: string, subagents: readonly Subagent[]): ListedAgent[]
```

**`offeredActions`** · `src/frontend/features/threads/threadWorkspace.ts:147-152` · function · ×1 files · ×2 uses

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

**`piGatewayId`** · `src/frontend/features/threads/piModels.ts:18-20` · function · ×1 files · ×2 uses

```ts
export function piGatewayId(model: PiModel): string
```

The gateway's `<provider>/<id>` of a Pi model.
The `id` of a model of provider `gateway` is that already: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.

**`piModelFor`** · `src/frontend/features/threads/piModels.ts:23-27` · function · ×1 files · ×1 uses

```ts
export function piModelFor(models: PiModel[], selector: string): PiModel | null
```

The model a catalog selector names, preferring the session's own provider to `gateway`.

**`piModelOf`** · `src/frontend/features/threads/piModels.ts:8-12` · function · ×1 files · ×1 uses

```ts
export function piModelOf(harness: Harness, model: Model): PiModel
```

Splits Pi's `<provider>/<id>` slug at its first slash; a model without one belongs to the harness.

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

**`pickedElementChip`** · `src/frontend/features/threads/previewPick.ts:60-73` · function · ×1 files · ×1 uses

```ts
export function pickedElementChip({ page, tag, label, text, selector, components, box, viewport }: PickedElement): { label: string; text: string }
```

The chip that stands for `element` in the composer, and what the agent reads in its place.

**`previewPageUrl`** · `src/frontend/features/threads/useWorkspacePreview.ts:61-71` · function · ×1 files · ×2 uses

```ts
export function previewPageUrl(preview: WorkspacePreview, agentPage: string): string | null
```

The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another site.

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

**`startPiNotifications`** · `src/frontend/features/threads/notifications.ts:23-91` · function · ×1 files · ×1 uses

```ts
export function startPiNotifications(tabs: PiNotificationTabs): () => void
```

Notify about the user's sessions; returns the stop.

**`timeLeftMs`** · `src/frontend/features/threads/WorkspaceProgress.tsx:50-55` · function · ×1 files · ×1 uses

```tsx
export function timeLeftMs(progress: GateProgress, now: number): number | null
```

The time until the last gate ends, null while it waits for other merges or a gate's usual time is unknown.

**`typedPrompt`** · `src/frontend/features/threads/skillText.ts:38-41` · function · ×1 files · ×1 uses

```ts
export function typedPrompt(sent: string): string
```

A sent prompt as the user typed it, a loaded skill as `$name`.

**`useDataReplacement`** · `src/frontend/features/threads/PreviewBody.tsx:46-59` · function · ×1 files · ×1 uses

```tsx
export function useDataReplacement(actions: PreviewStart): { ask: () => void; dialog: ReactNode }
```

Asks before the preview's data is replaced; `dialog` belongs beside the control that calls `ask`.

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness, empty until read.

**`useInboxSessions`** · `src/frontend/features/threads/inboxGroups.ts:55-60` · function · ×1 files · ×1 uses

```ts
export function useInboxSessions()
```

Every session with its status, merges and factory work included.

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:94-103` · function · ×1 files · ×1 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time in ms, updated when the earliest of `untils` still ahead passes.

**`useSessionStandings`** · `src/frontend/features/threads/sessionStandings.ts:30-33` · function · ×1 files · ×1 uses

```ts
export function useSessionStandings(rows: readonly SessionRow[]): SessionStandings
```

Tells the status of each of `rows`, kept current.

**`useSupervisedWorkReads`** · `src/frontend/features/threads/useSupervisedWork.ts:56-60` · function · ×1 files · ×1 uses

```ts
export function useSupervisedWorkReads(rows: readonly SessionRow[]): void
```

Keeps the factory work of `rows` current for the `held` functions, while the page is visible.

**`useThreadCommands`** · `src/frontend/features/threads/useThreadCommands.ts:27-51` · function · ×1 files · ×1 uses

```ts
export function useThreadCommands(threadId: ThreadId): ThreadCommands
```

**`useThreadSubagents`** · `src/frontend/features/threads/useThreadSubagents.ts:33-48` · function · ×1 files · ×1 uses

```ts
export function useThreadSubagents(threadId: string): readonly Subagent[]
```

Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works.

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:7-14` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(threadId: string): { usage: ThreadUsage | null; cacheHitRate: number | null }
```

The thread's sums, kept current while mounted; null until read.

**`useWatchedThreadWorkspaces`** · `src/frontend/features/threads/threadWorkspace.ts:19-46` · function · ×1 files · ×1 uses

```ts
export function useWatchedThreadWorkspaces(threadIds: readonly string[]): void
```

Keeps the workspaces of `threadIds` current while the caller is mounted and in view.

**`workspaceJob`** · `src/frontend/features/threads/threadWorkspace.ts:78-82` · function · ×1 files · ×1 uses

```ts
export function workspaceJob({ state, follow_up: followUp }: ThreadWorkspace): WorkspaceJob | null
```

The review or merge of `workspace` under way or due; null for a fix, which is its agent's turn.
