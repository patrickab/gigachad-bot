# `src/frontend/lib/domain/threads.ts`

Types of agent threads and their live events, plus the agent, model, turn and transcript rules thread views share.

An agent thread is a conversation with a coding agent run by a harness (an agent program) such as Pi. This file defines what the thread routes answer, what the live socket sends, and the harness-neutral transcript item that the desktop and the phone both render. It also holds the pure rules both must agree on: which agent name a thread shows, which model and thinking level a choice resolves to, where a turn starts and when it counts as in progress, and how loosely typed content in a transcript is read.

Consumes:
- The generated API schema for route answers and bodies
- harness-bridge's contract (`packages/harness-bridge/src/contract.ts`), imported for types only: event and item types are derived from it as JSON carries them

Provides:
- The socket protocol between browser and backend, including when a thread is read and which list to read again after each change frame
- The transcript item every agent view renders
- The agent name of a thread (`Coding` without an agent, none for a role or imported thread) and whether a place set the model so that the user's last model must not override it
- The key of a turn: a turn starts at each user item, or at the transcript's first item
- The rule that a thread waiting for an answer still has its turn in progress
- Safe readers for shell runs, widgets, previews, process ends and codemode scripts: content without the required fields gives null

Invariants:
- Differences between an engine type and its JSON form belong in the one `Wire` mapping, not in per-type copies
- Nested calls are listed parent before child: the depth computation relies on that order

Facts:
- `Wire` passes `Json` through unmapped: mapping its recursion fails the type check as infinitely circular
- The derived types state the current contract; an older running engine service can still omit a field, such as the `startedAt` of running calls
- A `subscribed` frame says the subscription stands, so reads made from then on miss no event; its `resumed` tells whether the `subscribe` carried a cursor
- After a `resync` frame the cursor was refused as expired or invalid: subscribe without a cursor and read the items again once `subscribed`
- A `tool_notice` is shown live and never stored, so a reload loses it
- A stored model choice on the retired Claude harness maps to Pi's `anthropic/<model>`, or to null when Pi does not list it
- That mapping drops the thinking level when the Pi model does not offer it, while a new choice is clamped to medium or the highest offered
- The model id `default` is a harness's own pick and names no model: it is chosen only when the harness lists no other
- The model pickers offer only available harnesses with models whose id ends in `-bare`; a new thread without a pick starts on the backend's default
- A tool result's `card` is passed on unread; the tool's renderer checks its shape
- A nested call without a result did not finish; one with an empty result succeeded
- An imported thread with `continuable` false accepts no engine action
- Some types are narrower than the schema (a search hit's item id, a command's description, a thread agent's version): the API module gets there by cast or by filling the gap

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../../../../packages/harness-bridge/src/contract.ts.md)
- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/content/WholeOutput.tsx`](../../components/content/WholeOutput.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](../../features/conversation/tools/CodemodeTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../features/conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/types.ts`](../../features/conversation/tools/types.ts.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../../features/mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](../../features/mobile/thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](../../features/mobile/thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../../features/mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../../features/mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptRows.ts`](../../features/mobile/thread/transcriptRows.ts.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](../../features/pi/InjectedContext.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](../../features/pi/PreviewBody.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/ShellOutput.tsx`](../../features/pi/ShellOutput.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../../features/pi/ThreadAsk.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/pi/piModels.ts`](../../features/pi/piModels.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../../features/pi/useWorkspacePreview.ts.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../../features/threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../../features/threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../../features/threads/useThreadBranches.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/lib/client/api/factory.ts`](../client/api/factory.ts.md)
- [`src/frontend/lib/client/api/pi.ts`](../client/api/pi.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../client/api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../client/api/workbench.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../client/state/liveThread.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](../client/state/threadTypes.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](../client/state/threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](../client/state/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](../client/state/transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../client/streams/threadSocket.ts.md)
- [`src/frontend/lib/domain/factoryNotices.ts`](factoryNotices.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSummary`](#interface-ThreadSummary) | type | ×19 | ×57 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `harnessSessionId` is the… | `src/frontend/lib/domain/threads.ts:236` |
| [`ThreadItem`](#interface-ThreadItem) | type | ×18 | ×98 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:199-222` |
| [`ModelRef`](#interface-ModelRef) | type | ×11 | ×21 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:92` |
| [`TakenBackMessage`](#interface-TakenBackMessage) | type | ×9 | ×9 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:89` |
| [`Harness`](#interface-Harness) | type | ×8 | ×10 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:62` |
| [`OutgoingImage`](#interface-OutgoingImage) | type | ×8 | ×11 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:264` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | type | ×8 | ×26 | The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what… | `src/frontend/lib/domain/threads.ts:270` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×7 | ×14 | Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:68` |
| [`Json`](#interface-Json) | type | ×7 | ×16 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`ThreadId`](#interface-ThreadId) | type | ×7 | ×63 |  | `src/frontend/lib/domain/threads.ts:33` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×6 | ×6 |  | `src/frontend/lib/domain/threads.ts:35` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×6 | ×10 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:132-137` |
| [`NestedToolCall`](#interface-NestedToolCall) | interface | ×5 | ×7 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:166-174` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×5 | ×7 | A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet. | `src/frontend/lib/domain/threads.ts:65` |
| [`SendMode`](#interface-SendMode) | type | ×5 | ×4 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:261` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | type | ×5 | ×14 | A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces). | `src/frontend/lib/domain/threads.ts:267` |
| [`UiPart`](#interface-UiPart) | type | ×5 | ×13 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `at` is an… | `src/frontend/lib/domain/threads.ts:228` |
| [`isTurnInProgress`](#interface-isTurnInProgress) | constant | ×5 | ×6 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:129` |
| [`modelRefFor`](#interface-modelRefFor) | function | ×5 | ×7 | `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without… | `src/frontend/lib/domain/threads.ts:316-319` |
| [`selectableHarnesses`](#interface-selectableHarnesses) | function | ×5 | ×6 | Harnesses a thread may start on or switch to: bare, available, with models. | `src/frontend/lib/domain/threads.ts:336-338` |
| [`AgentChoice`](#interface-AgentChoice) | type | ×4 | ×9 | An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:103` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:83` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | type | ×4 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:303` |
| [`PI_HARNESS`](#interface-PI_HARNESS) | constant | ×4 | ×8 | The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:322` |
| [`ThreadUsage`](#interface-ThreadUsage) | type | ×4 | ×9 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:86` |
| [`ToolStatusLine`](#interface-ToolStatusLine) | type | ×4 | ×7 | A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent. | `src/frontend/lib/domain/threads.ts:71` |
| [`TurnId`](#interface-TurnId) | type | ×4 | ×11 |  | `src/frontend/lib/domain/threads.ts:34` |
| [`Capability`](#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:40` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:54` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:57` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:45` |
| [`PLOT_UI_PART_TOOL`](#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:391` |
| [`SKILL_CALL`](#interface-SKILL_CALL) | constant | ×3 | ×3 | A text opening with a skill call, `$&lt;name>`; whether a skill has that name is for the library or the session to say. | `src/frontend/lib/domain/threads.ts:249` |
| [`ShortenedOutput`](#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:140-144` |
| [`SkillSummary`](#interface-SkillSummary) | type | ×3 | ×2 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:258` |
| [`ThreadCommand`](#interface-ThreadCommand) | type | ×3 | ×2 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:246` |
| [`ThreadContextFold`](#interface-ThreadContextFold) | type | ×3 | ×2 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:185-196` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | type | ×3 | ×3 | What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. | `src/frontend/lib/domain/threads.ts:95` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | type | ×3 | ×3 | Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. | `src/frontend/lib/domain/threads.ts:242` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×3 | ×7 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:126` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×3 | ×14 | The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is. | `src/frontend/lib/domain/threads.ts:51-53` |
| [`WorkspacePreview`](#interface-WorkspacePreview) | type | ×3 | ×6 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:273` |
| [`piCustomText`](#interface-piCustomText) | function | ×3 | ×3 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:553-557` |
| [`AgentIssue`](#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:100` |
| [`CODING_AGENT_NAME`](#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:112` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:37` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:55` |
| [`INHERITED_MODEL`](#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by… | `src/frontend/lib/domain/threads.ts:325` |
| [`ImageRef`](#interface-ImageRef) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:42` |
| [`Model`](#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:59` |
| [`NestedCallState`](#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:527` |
| [`NoticeLevel`](#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:44` |
| [`PREVIEW_UI_PART_TOOL`](#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:390` |
| [`SHELL_UI_PART_TOOL`](#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the UI-only part a thread's `!`/`!!` run records. | `src/frontend/lib/domain/threads.ts:362` |
| [`ThreadBranches`](#interface-ThreadBranches) | type | ×2 | ×4 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:97` |
| [`ToolNotice`](#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:74-80` |
| [`WIDGET_ERROR_UI_PART_TOOL`](#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:420` |
| [`WIDGET_UI_PART_TOOL`](#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose UI-only parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:389` |
| [`codemodeScriptOf`](#interface-codemodeScriptOf) | function | ×2 | ×2 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:522-525` |
| [`filePreviewOf`](#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:404-408` |
| [`firstNamedModel`](#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:328-330` |
| [`injectedContextLabel`](#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other… | `src/frontend/lib/domain/threads.ts:513-516` |
| [`isModelSetByPlace`](#interface-isModelSetByPlace) | function | ×2 | ×2 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:121-123` |
| [`nestedCallDepths`](#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:536-540` |
| [`nestedCallState`](#interface-nestedCallState) | function | ×2 | ×2 | How a nested call ended: no result means it never finished (contract codemode-calls). | `src/frontend/lib/domain/threads.ts:530-533` |
| [`newestWidgets`](#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:451-454` |
| [`plotTitleOf`](#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`). | `src/frontend/lib/domain/threads.ts:394-396` |
| [`poolMessageOf`](#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: who sent it, and its Markdown without the heading of ids; null for any… | `src/frontend/lib/domain/threads.ts:498-510` |
| [`shellRunOf`](#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:376-386` |
| [`shownFiles`](#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:457-460` |
| [`threadAgentName`](#interface-threadAgentName) | function | ×2 | ×2 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:115-118` |
| [`widgetErrorOf`](#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:429-433` |
| [`widgetOf`](#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:443-448` |
| [`CODEMODE_TOOL`](#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:519` |
| [`ImportedFrom`](#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on… | `src/frontend/lib/domain/threads.ts:239` |
| [`ProcessExit`](#interface-ProcessExit) | interface | ×1 | ×4 | A background process's end as its `processExit` part records it (contract engine-choice, "A background process that… | `src/frontend/lib/domain/threads.ts:466-473` |
| [`ShellRun`](#interface-ShellRun) | interface | ×1 | ×2 | A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). | `src/frontend/lib/domain/threads.ts:365-373` |
| [`TERMINAL_UI_PART_TOOL`](#interface-TERMINAL_UI_PART_TOOL) | constant | ×1 | ×2 | The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit`… | `src/frontend/lib/domain/threads.ts:463` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:41` |
| [`ThreadActivity`](#interface-ThreadActivity) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:56` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:275-277` |
| [`ThreadConfiguration`](#interface-ThreadConfiguration) | type | ×1 | ×2 | A thread's record and what it resolves to now; `agent` is the record's, `issues` are today's. | `src/frontend/lib/domain/threads.ts:109` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:279-300` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:146-158` |
| [`TurnResult`](#interface-TurnResult) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:43` |
| [`WireContextFold`](#interface-WireContextFold) | type | ×1 | ×1 | A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names… | `src/frontend/lib/domain/threads.ts:48` |
| [`ZETTELKASTEN_UI_PART_TOOL`](#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:410` |
| [`branchSyncTitle`](#interface-branchSyncTitle) | function | ×1 | ×1 | One line for the user on a `factory-sync` message, whose wording agent-factory owns (`syncMessage`, `conflictText`). | `src/frontend/lib/domain/threads.ts:543-550` |
| [`choiceOnServedHarness`](#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/&lt;slug>`. | `src/frontend/lib/domain/threads.ts:350-357` |
| [`isBrowserTool`](#interface-isBrowserTool) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/threads.ts:163` |
| [`processExitOf`](#interface-processExitOf) | function | ×1 | ×2 | The end a `processExit` part's content holds; null for any other content. | `src/frontend/lib/domain/threads.ts:476-480` |
| [`sessionSkillText`](#interface-sessionSkillText) | function | ×1 | ×1 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:252-255` |
| [`writtenNoteOf`](#interface-writtenNoteOf) | function | ×1 | ×1 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:413-418` |
| [`HarnessId`](#interface-HarnessId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:31` |
| [`ModelId`](#interface-ModelId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:32` |
| [`ShownFilePreview`](#interface-ShownFilePreview) | interface | ×0 | ×0 | A file of the thread's working directory the agent showed, by its absolute path. | `src/frontend/lib/domain/threads.ts:399-402` |
| [`ThreadAgent`](#interface-ThreadAgent) | type | ×0 | ×0 | The agent of a thread; `name` as it was at the thread's start. | `src/frontend/lib/domain/threads.ts:106` |
| [`ThreadWidget`](#interface-ThreadWidget) | interface | ×0 | ×0 | One version of a widget; `widget` is its id in the thread, the newest version counts. | `src/frontend/lib/domain/threads.ts:436-440` |
| [`ThreadWidgetError`](#interface-ThreadWidgetError) | interface | ×0 | ×0 | A script error of a widget; pending until the thread's next message takes it to the agent. | `src/frontend/lib/domain/threads.ts:423-427` |
| [`clampThinking`](#interface-clampThinking) | function | ×0 | ×0 | `level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns… | `src/frontend/lib/domain/threads.ts:310-313` |

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:236` · type · ×19 files · ×57 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
thread's work under it. `isSupervisor`: it started a factory wave.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:199-222` · type · ×18 files · ×98 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:92` · type · ×11 files · ×21 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:89` · type · ×9 files · ×9 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:62` · type · ×8 files · ×10 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:264` · type · ×8 files · ×11 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:270` · type · ×8 files · ×26 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what the backend does next by itself (`follow_up`).

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:68` · type · ×7 files · ×14 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:39` · type · ×7 files · ×16 uses

```ts
export type Json
```

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:33` · type · ×7 files · ×63 uses

```ts
export type ThreadId
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:35` · type · ×6 files · ×6 uses

```ts
export type CheckpointId
```

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:132-137` · interface · ×6 files · ×10 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-NestedToolCall"></a>

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:166-174` · interface · ×5 files · ×7 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:65` · type · ×5 files · ×7 uses

```ts
export type PendingMessage
```

A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:261` · type · ×5 files · ×4 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:267` · type · ×5 files · ×14 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces).

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:228` · type · ×5 files · ×13 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`at` is an ISO time.

<a id="interface-isTurnInProgress"></a>

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:129` · constant · ×5 files · ×6 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

<a id="interface-modelRefFor"></a>

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:316-319` · function · ×5 files · ×7 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without reasoning.

<a id="interface-selectableHarnesses"></a>

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:336-338` · function · ×5 files · ×6 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

Harnesses a thread may start on or switch to: bare, available, with models.

<a id="interface-AgentChoice"></a>

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:103` · type · ×4 files · ×9 uses

```ts
export type AgentChoice
```

An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:83` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:303` · type · ×4 files · ×5 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

<a id="interface-PI_HARNESS"></a>

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:322` · constant · ×4 files · ×8 uses

```ts
export const PI_HARNESS
```

The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists.

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:86` · type · ×4 files · ×9 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

<a id="interface-ToolStatusLine"></a>

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:71` · type · ×4 files · ×7 uses

```ts
export type ToolStatusLine
```

A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent.

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:34` · type · ×4 files · ×11 uses

```ts
export type TurnId
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:40` · type · ×3 files · ×4 uses

```ts
export type Capability
```

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:54` · type · ×3 files · ×4 uses

```ts
export type ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:57` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:45` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

<a id="interface-PLOT_UI_PART_TOOL"></a>

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:391` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

<a id="interface-SKILL_CALL"></a>

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:249` · constant · ×3 files · ×3 uses

```ts
export const SKILL_CALL
```

A text opening with a skill call, `$<name>`; whether a skill has that name is for the library or the session to say.

<a id="interface-ShortenedOutput"></a>

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:140-144` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:258` · type · ×3 files · ×2 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `$<name>`.

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:246` · type · ×3 files · ×2 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

<a id="interface-ThreadContextFold"></a>

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:185-196` · type · ×3 files · ×2 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:95` · type · ×3 files · ×3 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:242` · type · ×3 files · ×3 uses

```ts
export type ThreadSearchResult
```

Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:126` · type · ×3 files · ×7 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:51-53` · type · ×3 files · ×14 uses

```ts
export type TranscriptItem
```

The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is.

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:273` · type · ×3 files · ×6 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

<a id="interface-piCustomText"></a>

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:553-557` · function · ×3 files · ×3 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

<a id="interface-AgentIssue"></a>

**`AgentIssue`** · `src/frontend/lib/domain/threads.ts:100` · type · ×2 files · ×2 uses

```ts
export type AgentIssue
```

Why an agent does not work as described; `text` is ready to show. It never blocks a start.

<a id="interface-CODING_AGENT_NAME"></a>

**`CODING_AGENT_NAME`** · `src/frontend/lib/domain/threads.ts:112` · constant · ×2 files · ×4 uses

```ts
export const CODING_AGENT_NAME
```

The name clients show where no agent was chosen.

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/domain/threads.ts:37` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:55` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

<a id="interface-INHERITED_MODEL"></a>

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:325` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself.

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:42` · type · ×2 files · ×2 uses

```ts
export type ImageRef
```

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:59` · type · ×2 files · ×1 uses

```ts
export type Model
```

<a id="interface-NestedCallState"></a>

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:527` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:44` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

<a id="interface-PREVIEW_UI_PART_TOOL"></a>

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:390` · constant · ×2 files · ×3 uses

```ts
export const PREVIEW_UI_PART_TOOL
```

<a id="interface-SHELL_UI_PART_TOOL"></a>

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:362` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the UI-only part a thread's `!`/`!!` run records.

<a id="interface-ThreadBranches"></a>

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:97` · type · ×2 files · ×4 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:74-80` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice.

<a id="interface-WIDGET_ERROR_UI_PART_TOOL"></a>

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:420` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

<a id="interface-WIDGET_UI_PART_TOOL"></a>

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:389` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose UI-only parts are widgets: HTML pages the agent shows the user.

<a id="interface-codemodeScriptOf"></a>

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:522-525` · function · ×2 files · ×2 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

<a id="interface-filePreviewOf"></a>

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:404-408` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

<a id="interface-firstNamedModel"></a>

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:328-330` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

<a id="interface-injectedContextLabel"></a>

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:513-516` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other injection's summary.

<a id="interface-isModelSetByPlace"></a>

**`isModelSetByPlace`** · `src/frontend/lib/domain/threads.ts:121-123` · function · ×2 files · ×2 uses

```ts
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean
```

Whether the model is set by a place the user's most recently used model does not override: project, agent or thread.

<a id="interface-nestedCallDepths"></a>

**`nestedCallDepths`** · `src/frontend/lib/domain/threads.ts:536-540` · function · ×2 files · ×2 uses

```ts
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number>
```

Each nested call's depth below the row's own call: 0 for a call the row's tool made itself.

<a id="interface-nestedCallState"></a>

**`nestedCallState`** · `src/frontend/lib/domain/threads.ts:530-533` · function · ×2 files · ×2 uses

```ts
export function nestedCallState(call: NestedToolCall): NestedCallState
```

How a nested call ended: no result means it never finished (contract codemode-calls).

<a id="interface-newestWidgets"></a>

**`newestWidgets`** · `src/frontend/lib/domain/threads.ts:451-454` · function · ×2 files · ×2 uses

```ts
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget>
```

The newest version of every widget, by id.

<a id="interface-plotTitleOf"></a>

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:394-396` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`).

<a id="interface-poolMessageOf"></a>

**`poolMessageOf`** · `src/frontend/lib/domain/threads.ts:498-510` · function · ×2 files · ×2 uses

```ts
export function poolMessageOf(item: InjectedContextItem): { label: string; markdown: string } | null
```

A message of another agent as people read it: who sent it, and its Markdown without the heading of ids; null for any other injection.

<a id="interface-shellRunOf"></a>

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:376-386` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

<a id="interface-shownFiles"></a>

**`shownFiles`** · `src/frontend/lib/domain/threads.ts:457-460` · function · ×2 files · ×2 uses

```ts
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[]
```

The files the agent showed, each with its newest title.

<a id="interface-threadAgentName"></a>

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:115-118` · function · ×2 files · ×2 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

<a id="interface-widgetErrorOf"></a>

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:429-433` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

<a id="interface-widgetOf"></a>

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:443-448` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

<a id="interface-CODEMODE_TOOL"></a>

**`CODEMODE_TOOL`** · `src/frontend/lib/domain/threads.ts:519` · constant · ×1 files · ×2 uses

```ts
export const CODEMODE_TOOL
```

The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:239` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread.

<a id="interface-ProcessExit"></a>

**`ProcessExit`** · `src/frontend/lib/domain/threads.ts:466-473` · interface · ×1 files · ×4 uses

```ts
export interface ProcessExit
```

A background process's end as its `processExit` part records it (contract engine-choice, "A background process that ended").

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:365-373` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands").

<a id="interface-TERMINAL_UI_PART_TOOL"></a>

**`TERMINAL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:463` · constant · ×1 files · ×2 uses

```ts
export const TERMINAL_UI_PART_TOOL
```

The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit` part.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:41` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadActivity"></a>

**`ThreadActivity`** · `src/frontend/lib/domain/threads.ts:56` · type · ×1 files · ×1 uses

```ts
export type ThreadActivity
```

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:275-277` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadConfiguration"></a>

**`ThreadConfiguration`** · `src/frontend/lib/domain/threads.ts:109` · type · ×1 files · ×2 uses

```ts
export type ThreadConfiguration
```

A thread's record and what it resolves to now; `agent` is the record's, `issues` are today's.

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:279-300` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:146-158` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:43` · type · ×1 files · ×1 uses

```ts
export type TurnResult
```

<a id="interface-WireContextFold"></a>

**`WireContextFold`** · `src/frontend/lib/domain/threads.ts:48` · type · ×1 files · ×1 uses

```ts
export type WireContextFold
```

A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names them otherwise.

<a id="interface-ZETTELKASTEN_UI_PART_TOOL"></a>

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:410` · constant · ×1 files · ×1 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

<a id="interface-branchSyncTitle"></a>

**`branchSyncTitle`** · `src/frontend/lib/domain/threads.ts:543-550` · function · ×1 files · ×1 uses

```ts
export function branchSyncTitle(text: string): string
```

One line for the user on a `factory-sync` message, whose wording agent-factory owns (`syncMessage`, `conflictText`).

<a id="interface-choiceOnServedHarness"></a>

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:350-357` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/<slug>`.

- Its thinking is kept when the Pi model offers it, else dropped
- Null when Pi lists no such model; any other choice is returned unchanged

<a id="interface-isBrowserTool"></a>

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:163` · constant · ×1 files · ×3 uses

```ts
export const isBrowserTool
```

<a id="interface-processExitOf"></a>

**`processExitOf`** · `src/frontend/lib/domain/threads.ts:476-480` · function · ×1 files · ×2 uses

```ts
export function processExitOf(content: unknown): ProcessExit | null
```

The end a `processExit` part's content holds; null for any other content.

<a id="interface-sessionSkillText"></a>

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:252-255` · function · ×1 files · ×1 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

<a id="interface-writtenNoteOf"></a>

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:413-418` · function · ×1 files · ×1 uses

```ts
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null
```

The zettelkasten note a part's content says was written, null for any other content.

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/frontend/lib/domain/threads.ts:31` · type · ×0 files · ×0 uses

```ts
export type HarnessId
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/frontend/lib/domain/threads.ts:32` · type · ×0 files · ×0 uses

```ts
export type ModelId
```

<a id="interface-ShownFilePreview"></a>

**`ShownFilePreview`** · `src/frontend/lib/domain/threads.ts:399-402` · interface · ×0 files · ×0 uses

```ts
export interface ShownFilePreview
```

A file of the thread's working directory the agent showed, by its absolute path.

<a id="interface-ThreadAgent"></a>

**`ThreadAgent`** · `src/frontend/lib/domain/threads.ts:106` · type · ×0 files · ×0 uses

```ts
export type ThreadAgent
```

The agent of a thread; `name` as it was at the thread's start.

<a id="interface-ThreadWidget"></a>

**`ThreadWidget`** · `src/frontend/lib/domain/threads.ts:436-440` · interface · ×0 files · ×0 uses

```ts
export interface ThreadWidget
```

One version of a widget; `widget` is its id in the thread, the newest version counts.

<a id="interface-ThreadWidgetError"></a>

**`ThreadWidgetError`** · `src/frontend/lib/domain/threads.ts:423-427` · interface · ×0 files · ×0 uses

```ts
export interface ThreadWidgetError
```

A script error of a widget; pending until the thread's next message takes it to the agent.

<a id="interface-clampThinking"></a>

**`clampThinking`** · `src/frontend/lib/domain/threads.ts:310-313` · function · ×0 files · ×0 uses

```ts
export function clampThinking(level: string, levels: string[]): string
```

`level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns thinking off).
