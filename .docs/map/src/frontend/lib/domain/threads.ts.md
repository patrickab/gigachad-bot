# `src/frontend/lib/domain/threads.ts`

Types of agent threads and their live event stream, plus the model choice, turn and transcript rules thread views share.

An agent thread is a conversation with a coding agent run by a harness (an agent program) such as Pi. This file defines what the thread routes answer, what the live socket sends, and the harness-neutral transcript item that the desktop and the phone both render. It also holds the pure rules both must agree on: which model and thinking level a choice resolves to, when a turn counts as in progress, and how loosely typed content in a transcript is read.

Consumes:
- The generated API schema for route answers and bodies
- harness-bridge's contract (`packages/harness-bridge/src/contract.ts`), imported for types only: event and item types are derived from it as JSON carries them

Provides:
- The socket protocol between browser and backend, including which list to read again after each change frame
- The transcript item every agent view renders
- The rule that a thread waiting for an answer still has its turn in progress
- Safe readers for shell runs, widgets, previews, process ends and codemode scripts: content without the required fields gives null

Invariants:
- Differences between an engine type and its JSON form belong in the one `Wire` mapping, not in per-type copies
- Nested calls are listed parent before child: the depth computation relies on that order

Facts:
- `Wire` passes `Json` through unmapped: mapping its recursion fails the type check as infinitely circular
- The derived types state the current contract; an older running engine service can still omit a field, such as the `startedAt` of running calls
- After a `resync` frame the cursor was refused as expired or invalid: read the items again and subscribe without a cursor
- A `tool_notice` is shown live and never stored, so a reload loses it
- A stored model choice on the retired Claude harness maps to Pi's `anthropic/<model>`, or to null when Pi does not list it
- That mapping drops the thinking level when the Pi model does not offer it, while a new choice is clamped to medium or the highest offered
- The model id `default` is a harness's own pick and names no model: it is chosen only when the harness lists no other
- The model pickers offer only available harnesses with models whose id ends in `-bare`; a new thread without a pick starts on the backend's default
- A tool result's `card` is passed on unread; the tool's renderer checks its shape
- A nested call without a result did not finish; one with an empty result succeeded
- An imported thread with `continuable` false accepts no engine action
- Some types are narrower than the schema (a search hit's item id, a command's description): the API module gets there by cast or by filling the gap

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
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
- [`src/frontend/features/pi/InjectedContext.tsx`](../../features/pi/InjectedContext.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](../../features/pi/PreviewBody.tsx.md)
- [`src/frontend/features/pi/ShellOutput.tsx`](../../features/pi/ShellOutput.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/pi/piModels.ts`](../../features/pi/piModels.ts.md)
- [`src/frontend/features/pi/subagents.ts`](../../features/pi/subagents.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](../../features/pi/useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](../../features/pi/useThreadSubagents.ts.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../../features/pi/useWorkspacePreview.ts.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../client/api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../client/api/workbench.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../client/state/liveThread.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](../client/state/threadTypes.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](../client/state/threadUsage.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](../client/state/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](../client/state/transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../client/streams/threadSocket.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadItem`](#interface-ThreadItem) | type | ×17 | ×96 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:313-336` |
| [`ThreadSummary`](#interface-ThreadSummary) | type | ×17 | ×50 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `harnessSessionId` is the… | `src/frontend/lib/domain/threads.ts:350` |
| [`ModelRef`](#interface-ModelRef) | type | ×10 | ×19 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:240` |
| [`TakenBackMessage`](#interface-TakenBackMessage) | type | ×9 | ×9 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:237` |
| [`Harness`](#interface-Harness) | type | ×8 | ×10 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:63` |
| [`Json`](#interface-Json) | type | ×8 | ×17 |  | `src/frontend/lib/domain/threads.ts:29` |
| [`OutgoingImage`](#interface-OutgoingImage) | type | ×8 | ×10 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:369` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×7 | ×14 | Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:170` |
| [`isTurnInProgress`](#interface-isTurnInProgress) | constant | ×7 | ×7 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:251` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×6 | ×6 |  | `src/frontend/lib/domain/threads.ts:24` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×6 | ×10 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:254-257` |
| [`NestedToolCall`](#interface-NestedToolCall) | interface | ×5 | ×7 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:277-285` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×5 | ×7 | A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet. | `src/frontend/lib/domain/threads.ts:167` |
| [`ThreadId`](#interface-ThreadId) | type | ×5 | ×50 |  | `src/frontend/lib/domain/threads.ts:22` |
| [`UiPart`](#interface-UiPart) | type | ×5 | ×13 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `toolCallId`… | `src/frontend/lib/domain/threads.ts:342` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:190` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | type | ×4 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:402` |
| [`SendMode`](#interface-SendMode) | type | ×4 | ×3 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:366` |
| [`ThreadUsage`](#interface-ThreadUsage) | type | ×4 | ×9 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:193` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | type | ×4 | ×12 | The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what… | `src/frontend/lib/domain/threads.ts:375` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | type | ×4 | ×11 | A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces). | `src/frontend/lib/domain/threads.ts:372` |
| [`ToolStatusLine`](#interface-ToolStatusLine) | type | ×4 | ×7 | A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent. | `src/frontend/lib/domain/threads.ts:173` |
| [`TurnId`](#interface-TurnId) | type | ×4 | ×11 |  | `src/frontend/lib/domain/threads.ts:23` |
| [`modelRefFor`](#interface-modelRefFor) | function | ×4 | ×6 | `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without… | `src/frontend/lib/domain/threads.ts:415-418` |
| [`selectableHarnesses`](#interface-selectableHarnesses) | function | ×4 | ×5 | Harnesses a thread may start on or switch to: bare, available, with models. | `src/frontend/lib/domain/threads.ts:435-437` |
| [`Capability`](#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:31-56` |
| [`ContextUsage`](#interface-ContextUsage) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:184-187` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:211-225` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:109-113` |
| [`SkillSummary`](#interface-SkillSummary) | type | ×3 | ×2 | A skill of the user's library, called as `/skill:&lt;name>`. | `src/frontend/lib/domain/threads.ts:363` |
| [`ThreadCommand`](#interface-ThreadCommand) | type | ×3 | ×2 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:360` |
| [`ThreadContextFold`](#interface-ThreadContextFold) | type | ×3 | ×2 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:296-307` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | type | ×3 | ×3 | Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. | `src/frontend/lib/domain/threads.ts:356` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×3 | ×7 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:248` |
| [`WorkspacePreview`](#interface-WorkspacePreview) | type | ×3 | ×5 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:378` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:27` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×2 | ×2 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:199-209` |
| [`ImageRef`](#interface-ImageRef) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:94-97` |
| [`Model`](#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:60` |
| [`NestedCallState`](#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:590` |
| [`NoticeLevel`](#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:115` |
| [`PI_HARNESS`](#interface-PI_HARNESS) | constant | ×2 | ×4 | The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:421` |
| [`PREVIEW_UI_PART_TOOL`](#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:489` |
| [`SHELL_UI_PART_TOOL`](#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the UI-only part a thread's `!`/`!!` run records. | `src/frontend/lib/domain/threads.ts:461` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | type | ×2 | ×2 | What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. | `src/frontend/lib/domain/threads.ts:243` |
| [`ToolNotice`](#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:176-182` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:143-164` |
| [`WIDGET_ERROR_UI_PART_TOOL`](#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:503` |
| [`WIDGET_UI_PART_TOOL`](#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose UI-only parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:488` |
| [`codemodeScriptOf`](#interface-codemodeScriptOf) | function | ×2 | ×2 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:585-588` |
| [`filePreviewOf`](#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:497-501` |
| [`firstNamedModel`](#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:427-429` |
| [`injectedContextLabel`](#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows: an ended process's name and how it ended, any other injection's summary. | `src/frontend/lib/domain/threads.ts:577-579` |
| [`isBrowserTool`](#interface-isBrowserTool) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:274` |
| [`nestedCallDepths`](#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:599-603` |
| [`nestedCallState`](#interface-nestedCallState) | function | ×2 | ×2 | How a nested call ended: no result means it never finished (contract codemode-calls). | `src/frontend/lib/domain/threads.ts:593-596` |
| [`newestWidgets`](#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:534-537` |
| [`piCustomText`](#interface-piCustomText) | function | ×2 | ×2 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:606-610` |
| [`shellRunOf`](#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:475-485` |
| [`shownFiles`](#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:540-543` |
| [`widgetErrorOf`](#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:512-516` |
| [`widgetOf`](#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:526-531` |
| [`CODEMODE_TOOL`](#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:582` |
| [`INHERITED_MODEL`](#interface-INHERITED_MODEL) | constant | ×1 | ×1 | The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by… | `src/frontend/lib/domain/threads.ts:424` |
| [`ImportedFrom`](#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on… | `src/frontend/lib/domain/threads.ts:353` |
| [`ProcessExit`](#interface-ProcessExit) | interface | ×1 | ×4 | A background process's end as its `processExit` part records it (contract engine-choice, "A background process that… | `src/frontend/lib/domain/threads.ts:549-556` |
| [`ShellRun`](#interface-ShellRun) | interface | ×1 | ×2 | A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). | `src/frontend/lib/domain/threads.ts:464-472` |
| [`TERMINAL_UI_PART_TOOL`](#interface-TERMINAL_UI_PART_TOOL) | constant | ×1 | ×2 | The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit`… | `src/frontend/lib/domain/threads.ts:546` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:58` |
| [`ThreadActivity`](#interface-ThreadActivity) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:227-234` |
| [`ThreadBranches`](#interface-ThreadBranches) | type | ×1 | ×2 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:245` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:380-382` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:384-399` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:259-269` |
| [`TurnResult`](#interface-TurnResult) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:89-92` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:196` |
| [`WireContextFold`](#interface-WireContextFold) | type | ×1 | ×1 | A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names… | `src/frontend/lib/domain/threads.ts:310` |
| [`choiceOnServedHarness`](#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/&lt;slug>`. | `src/frontend/lib/domain/threads.ts:449-456` |
| [`processExitOf`](#interface-processExitOf) | function | ×1 | ×2 | The end a `processExit` part's content holds; null for any other content. | `src/frontend/lib/domain/threads.ts:559-563` |
| [`HarnessId`](#interface-HarnessId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:25` |
| [`InjectedContext`](#interface-InjectedContext) | interface | ×0 | ×0 | A text for the agent that did not come from the user (`text`), with a one-line `summary` for the user. | `src/frontend/lib/domain/threads.ts:134-141` |
| [`InjectionOutcome`](#interface-InjectionOutcome) | type | ×0 | ×0 | How the user should read an injection's summary. | `src/frontend/lib/domain/threads.ts:131` |
| [`InjectionSource`](#interface-InjectionSource) | type | ×0 | ×0 | Who injected a context: a background process gigachad runs, a tool of a tool server, or gigachad itself. | `src/frontend/lib/domain/threads.ts:125-128` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `src/frontend/lib/domain/threads.ts:100` |
| [`ModelId`](#interface-ModelId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:21` |
| [`Notice`](#interface-Notice) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:117-122` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×0 | ×0 | harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. | `src/frontend/lib/domain/threads.ts:66-79` |
| [`ShownFilePreview`](#interface-ShownFilePreview) | interface | ×0 | ×0 | A file of the thread's working directory the agent showed, by its absolute path. | `src/frontend/lib/domain/threads.ts:492-495` |
| [`StatusLine`](#interface-StatusLine) | interface | ×0 | ×0 | `text: null`: the line with this `key` is cleared. | `src/frontend/lib/domain/threads.ts:103-107` |
| [`ThreadWidget`](#interface-ThreadWidget) | interface | ×0 | ×0 | One version of a widget; `widget` is its id in the thread, the newest version counts. | `src/frontend/lib/domain/threads.ts:519-523` |
| [`ThreadWidgetError`](#interface-ThreadWidgetError) | interface | ×0 | ×0 | A script error of a widget; pending until the thread's next message takes it to the agent. | `src/frontend/lib/domain/threads.ts:506-510` |
| [`TurnUsage`](#interface-TurnUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:81-87` |
| [`clampThinking`](#interface-clampThinking) | function | ×0 | ×0 | `level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns… | `src/frontend/lib/domain/threads.ts:409-412` |

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:313-336` · type · ×17 files · ×96 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:350` · type · ×17 files · ×50 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
thread's work under it. `isSupervisor`: it started a factory wave.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:240` · type · ×10 files · ×19 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:237` · type · ×9 files · ×9 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:63` · type · ×8 files · ×10 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:29` · type · ×8 files · ×17 uses

```ts
export type Json
```

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:369` · type · ×8 files · ×10 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:170` · type · ×7 files · ×14 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured.

<a id="interface-isTurnInProgress"></a>

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:251` · constant · ×7 files · ×7 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:24` · type · ×6 files · ×6 uses

```ts
export type CheckpointId
```

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:254-257` · interface · ×6 files · ×10 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-NestedToolCall"></a>

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:277-285` · interface · ×5 files · ×7 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:167` · type · ×5 files · ×7 uses

```ts
export type PendingMessage
```

A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:22` · type · ×5 files · ×50 uses

```ts
export type ThreadId
```

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:342` · type · ×5 files · ×13 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`toolCallId` is null for output published after its call returned; `at` is an ISO time.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:190` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:402` · type · ×4 files · ×5 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:366` · type · ×4 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:193` · type · ×4 files · ×9 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:375` · type · ×4 files · ×12 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what the backend does next by itself (`follow_up`).

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:372` · type · ×4 files · ×11 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces).

<a id="interface-ToolStatusLine"></a>

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:173` · type · ×4 files · ×7 uses

```ts
export type ToolStatusLine
```

A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent.

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:23` · type · ×4 files · ×11 uses

```ts
export type TurnId
```

<a id="interface-modelRefFor"></a>

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:415-418` · function · ×4 files · ×6 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without reasoning.

<a id="interface-selectableHarnesses"></a>

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:435-437` · function · ×4 files · ×5 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

Harnesses a thread may start on or switch to: bare, available, with models.

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:31-56` · type · ×3 files · ×4 uses

```ts
export type Capability
```

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:184-187` · interface · ×3 files · ×4 uses

```ts
export interface ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:211-225` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:109-113` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:363` · type · ×3 files · ×2 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `/skill:<name>`.

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:360` · type · ×3 files · ×2 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

<a id="interface-ThreadContextFold"></a>

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:296-307` · type · ×3 files · ×2 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:356` · type · ×3 files · ×3 uses

```ts
export type ThreadSearchResult
```

Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:248` · type · ×3 files · ×7 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:378` · type · ×3 files · ×5 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/domain/threads.ts:27` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:199-209` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:94-97` · interface · ×2 files · ×2 uses

```ts
export interface ImageRef
```

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:60` · type · ×2 files · ×1 uses

```ts
export type Model
```

<a id="interface-NestedCallState"></a>

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:590` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:115` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

<a id="interface-PI_HARNESS"></a>

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:421` · constant · ×2 files · ×4 uses

```ts
export const PI_HARNESS
```

The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists.

<a id="interface-PREVIEW_UI_PART_TOOL"></a>

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:489` · constant · ×2 files · ×3 uses

```ts
export const PREVIEW_UI_PART_TOOL
```

<a id="interface-SHELL_UI_PART_TOOL"></a>

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:461` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the UI-only part a thread's `!`/`!!` run records.

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:243` · type · ×2 files · ×2 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`.

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:176-182` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:143-164` · type · ×2 files · ×6 uses

```ts
export type TranscriptItem
```

<a id="interface-WIDGET_ERROR_UI_PART_TOOL"></a>

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:503` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

<a id="interface-WIDGET_UI_PART_TOOL"></a>

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:488` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose UI-only parts are widgets: HTML pages the agent shows the user.

<a id="interface-codemodeScriptOf"></a>

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:585-588` · function · ×2 files · ×2 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

<a id="interface-filePreviewOf"></a>

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:497-501` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

<a id="interface-firstNamedModel"></a>

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:427-429` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

<a id="interface-injectedContextLabel"></a>

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:577-579` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows: an ended process's name and how it ended, any other injection's summary.

<a id="interface-isBrowserTool"></a>

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:274` · constant · ×2 files · ×3 uses

```ts
export const isBrowserTool
```

<a id="interface-nestedCallDepths"></a>

**`nestedCallDepths`** · `src/frontend/lib/domain/threads.ts:599-603` · function · ×2 files · ×2 uses

```ts
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number>
```

Each nested call's depth below the row's own call: 0 for a call the row's tool made itself.

<a id="interface-nestedCallState"></a>

**`nestedCallState`** · `src/frontend/lib/domain/threads.ts:593-596` · function · ×2 files · ×2 uses

```ts
export function nestedCallState(call: NestedToolCall): NestedCallState
```

How a nested call ended: no result means it never finished (contract codemode-calls).

<a id="interface-newestWidgets"></a>

**`newestWidgets`** · `src/frontend/lib/domain/threads.ts:534-537` · function · ×2 files · ×2 uses

```ts
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget>
```

The newest version of every widget, by id.

<a id="interface-piCustomText"></a>

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:606-610` · function · ×2 files · ×2 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

<a id="interface-shellRunOf"></a>

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:475-485` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

<a id="interface-shownFiles"></a>

**`shownFiles`** · `src/frontend/lib/domain/threads.ts:540-543` · function · ×2 files · ×2 uses

```ts
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[]
```

The files the agent showed, each with its newest title.

<a id="interface-widgetErrorOf"></a>

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:512-516` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

<a id="interface-widgetOf"></a>

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:526-531` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

<a id="interface-CODEMODE_TOOL"></a>

**`CODEMODE_TOOL`** · `src/frontend/lib/domain/threads.ts:582` · constant · ×1 files · ×2 uses

```ts
export const CODEMODE_TOOL
```

The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls.

<a id="interface-INHERITED_MODEL"></a>

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:424` · constant · ×1 files · ×1 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:353` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread.

<a id="interface-ProcessExit"></a>

**`ProcessExit`** · `src/frontend/lib/domain/threads.ts:549-556` · interface · ×1 files · ×4 uses

```ts
export interface ProcessExit
```

A background process's end as its `processExit` part records it (contract engine-choice, "A background process that ended").

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:464-472` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands").

<a id="interface-TERMINAL_UI_PART_TOOL"></a>

**`TERMINAL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:546` · constant · ×1 files · ×2 uses

```ts
export const TERMINAL_UI_PART_TOOL
```

The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit` part.

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:58` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadActivity"></a>

**`ThreadActivity`** · `src/frontend/lib/domain/threads.ts:227-234` · type · ×1 files · ×1 uses

```ts
export type ThreadActivity
```

<a id="interface-ThreadBranches"></a>

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:245` · type · ×1 files · ×2 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:380-382` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:384-399` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:259-269` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:89-92` · type · ×1 files · ×1 uses

```ts
export type TurnResult
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:196` · type · ×1 files · ×0 uses

```ts
export type UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

<a id="interface-WireContextFold"></a>

**`WireContextFold`** · `src/frontend/lib/domain/threads.ts:310` · type · ×1 files · ×1 uses

```ts
export type WireContextFold
```

A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names them otherwise.

<a id="interface-choiceOnServedHarness"></a>

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:449-456` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/<slug>`.

- Its thinking is kept when the Pi model offers it, else dropped
- Null when Pi lists no such model; any other choice is returned unchanged

<a id="interface-processExitOf"></a>

**`processExitOf`** · `src/frontend/lib/domain/threads.ts:559-563` · function · ×1 files · ×2 uses

```ts
export function processExitOf(content: unknown): ProcessExit | null
```

The end a `processExit` part's content holds; null for any other content.

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×0 files · ×0 uses

```ts
export type HarnessId
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/frontend/lib/domain/threads.ts:25` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-InjectedContext"></a>

**`InjectedContext`** · `src/frontend/lib/domain/threads.ts:134-141` · interface · ×0 files · ×0 uses

```ts
export interface InjectedContext
```

A text for the agent that did not come from the user (`text`), with a one-line `summary` for the user.

<a id="interface-InjectionOutcome"></a>

**`InjectionOutcome`** · `src/frontend/lib/domain/threads.ts:131` · type · ×0 files · ×0 uses

```ts
export type InjectionOutcome
```

How the user should read an injection's summary.

<a id="interface-InjectionSource"></a>

**`InjectionSource`** · `src/frontend/lib/domain/threads.ts:125-128` · type · ×0 files · ×0 uses

```ts
export type InjectionSource
```

Who injected a context: a background process gigachad runs, a tool of a tool server, or gigachad itself.

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `src/frontend/lib/domain/threads.ts:100` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-ModelId"></a>

**`ModelId`** · `src/frontend/lib/domain/threads.ts:21` · type · ×0 files · ×0 uses

```ts
export type ModelId
```

<a id="interface-Notice"></a>

**`Notice`** · `src/frontend/lib/domain/threads.ts:117-122` · interface · ×0 files · ×0 uses

```ts
export interface Notice
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/frontend/lib/domain/threads.ts:66-79` · interface · ×0 files · ×0 uses

```ts
export interface SessionSummary
```

harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`.

<a id="interface-ShownFilePreview"></a>

**`ShownFilePreview`** · `src/frontend/lib/domain/threads.ts:492-495` · interface · ×0 files · ×0 uses

```ts
export interface ShownFilePreview
```

A file of the thread's working directory the agent showed, by its absolute path.

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/frontend/lib/domain/threads.ts:103-107` · interface · ×0 files · ×0 uses

```ts
export interface StatusLine
```

`text: null`: the line with this `key` is cleared.

<a id="interface-ThreadWidget"></a>

**`ThreadWidget`** · `src/frontend/lib/domain/threads.ts:519-523` · interface · ×0 files · ×0 uses

```ts
export interface ThreadWidget
```

One version of a widget; `widget` is its id in the thread, the newest version counts.

<a id="interface-ThreadWidgetError"></a>

**`ThreadWidgetError`** · `src/frontend/lib/domain/threads.ts:506-510` · interface · ×0 files · ×0 uses

```ts
export interface ThreadWidgetError
```

A script error of a widget; pending until the thread's next message takes it to the agent.

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/frontend/lib/domain/threads.ts:81-87` · interface · ×0 files · ×0 uses

```ts
export interface TurnUsage
```

<a id="interface-clampThinking"></a>

**`clampThinking`** · `src/frontend/lib/domain/threads.ts:409-412` · function · ×0 files · ×0 uses

```ts
export function clampThinking(level: string, levels: string[]): string
```

`level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns thinking off).
