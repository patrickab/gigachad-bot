# `src/frontend/lib/domain/threads.ts`

Types of agent threads and their live events, plus the model and transcript rules that thread views share.

An agent thread is a conversation with a coding agent run by a harness (an agent program) such as Pi. This file defines what the thread routes and the live socket send, the harness-neutral transcript item that views render, and the pure rules they must agree on, such as which model a thread can run and how tool output is read.

Consumes:
- The generated API schema for route answers and bodies
- harness-bridge's contract, imported for types only: event and item types are derived from it as JSON carries them

Provides:
- The frames of the thread socket, including what to read again after each change frame
- The transcript item agent views render
- Which agent name a thread shows, which model and thinking level a choice resolves to, where a turn starts and when it is in progress
- Safe readers of loosely typed content (shell runs, widgets, previews, process ends, written notes, codemode scripts) that answer null without the required fields
- Readable labels for injected context, other agents' messages and the factory's branch sync messages

Invariants:
- Differences between an engine type and its JSON form belong in the one `Wire` mapping, not in per-type copies
- The pool message headings read here must match what harness-bridge's `messagePools/agentText.ts` writes
- The branch sync patterns must match `syncMessage` and `conflictText` of agent-factory
- Nested calls are listed parent before child: the depth computation relies on that order

Facts:
- `Wire` passes `Json` through unmapped, because mapping its recursion does not terminate
- A backend older than the page leaves `agent`, `harnessSessionId` and `isSupervisor` out of a thread summary
- A thread waiting for an answer still has its turn in progress
- A `tool_notice` is shown live and never stored
- A long tool output arrives shortened, with its full length beside it
- A stored model choice on the retired Claude harness maps to Pi's `anthropic/<model>`, or null when Pi does not list it; it drops a thinking level the model lacks, while a new choice is clamped to medium or the highest offered
- The model id `default` names no model and is picked only when a harness lists no other
- Selectable harnesses are the available ones with models whose id ends in `-bare`
- A nested call without a result did not finish; a successful one has empty content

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
- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../../features/mobile/thread/ThreadBriefing.tsx.md)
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
- [`src/frontend/features/pi/ThreadSubagents.tsx`](../../features/pi/ThreadSubagents.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/features/pi/inboxGroups.ts`](../../features/pi/inboxGroups.ts.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/pi/piModels.ts`](../../features/pi/piModels.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](../../features/pi/searchFocus.ts.md)
- [`src/frontend/features/pi/session-page/News.tsx`](../../features/pi/session-page/News.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](../../features/pi/session-page/OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/sessionLog.ts`](../../features/pi/session-page/sessionLog.ts.md)
- [`src/frontend/features/pi/session-page/useSessionLog.ts`](../../features/pi/session-page/useSessionLog.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../../features/pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../../features/pi/useWorkspacePreview.ts.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../features/threads/DecisionCard.tsx.md)
- [`src/frontend/features/threads/PasskeyApproval.tsx`](../../features/threads/PasskeyApproval.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](../../features/threads/SessionHistory.tsx.md)
- [`src/frontend/features/threads/WorkspaceProgress.tsx`](../../features/threads/WorkspaceProgress.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/threads/decisionAnswers.ts`](../../features/threads/decisionAnswers.ts.md)
- [`src/frontend/features/threads/mergeSteps.ts`](../../features/threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/sessionHistory.ts`](../../features/threads/sessionHistory.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useRejections.ts`](../../features/threads/useRejections.ts.md)
- [`src/frontend/features/threads/useThreadBranches.ts`](../../features/threads/useThreadBranches.ts.md)
- [`src/frontend/features/threads/useThreadCommands.ts`](../../features/threads/useThreadCommands.ts.md)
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
| [`ThreadItem`](#interface-ThreadItem) | type | ×19 | ×85 | One item of a transcript as every agent view shows it, whatever harness ran the thread. | `src/frontend/lib/domain/threads.ts:178-200` |
| [`ThreadSummary`](#interface-ThreadSummary) | type | ×18 | ×44 | A thread as lists and headers show it. | `src/frontend/lib/domain/threads.ts:230` |
| [`ModelRef`](#interface-ModelRef) | type | ×11 | ×21 | The model a thread runs; `thinking` is null for the harness's own level. | `src/frontend/lib/domain/threads.ts:74` |
| [`SessionDecision`](#interface-SessionDecision) | type | ×9 | ×21 | What a session's agent left to the user; open until `answeredAt` is set. | `src/frontend/lib/domain/threads.ts:213` |
| [`TakenBackMessage`](#interface-TakenBackMessage) | type | ×9 | ×9 | A waiting message taken off the queue, to change and send again. | `src/frontend/lib/domain/threads.ts:71` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | type | ×9 | ×26 | The factory workspace a thread works in; `follow_up` is what the backend does next by itself. | `src/frontend/lib/domain/threads.ts:267` |
| [`Harness`](#interface-Harness) | type | ×8 | ×10 | An agent program such as Pi and what it can do; `available` false: it cannot start threads now. | `src/frontend/lib/domain/threads.ts:47` |
| [`OutgoingImage`](#interface-OutgoingImage) | type | ×8 | ×11 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:257` |
| [`ThreadId`](#interface-ThreadId) | type | ×8 | ×73 |  | `src/frontend/lib/domain/threads.ts:19` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×7 | ×14 | Where the thread's context tokens go; `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:53` |
| [`Json`](#interface-Json) | type | ×7 | ×16 |  | `src/frontend/lib/domain/threads.ts:24` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×7 | ×14 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:115-120` |
| [`NestedToolCall`](#interface-NestedToolCall) | interface | ×5 | ×7 | A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. | `src/frontend/lib/domain/threads.ts:149-157` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | type | ×5 | ×8 | A secret or passkey an agent asked for, open until the user answers or declines it. For a passkey `name` is the host of… | `src/frontend/lib/domain/threads.ts:298` |
| [`PasskeyApprovalAnswer`](#interface-PasskeyApprovalAnswer) | type | ×5 | ×7 |  | `src/frontend/lib/domain/threads.ts:299` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×5 | ×8 | A message to a running thread that the agent has not read yet. | `src/frontend/lib/domain/threads.ts:50` |
| [`SendMode`](#interface-SendMode) | type | ×5 | ×4 | `prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:254` |
| [`SessionLog`](#interface-SessionLog) | type | ×5 | ×8 | Reports newest first, decisions oldest first. | `src/frontend/lib/domain/threads.ts:217` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | type | ×5 | ×21 | A thread's factory workspace, null when it has none, and its preview. | `src/frontend/lib/domain/threads.ts:264` |
| [`UiPart`](#interface-UiPart) | type | ×5 | ×13 | Tool output for people, which the agent never reads; `at` is an ISO time. | `src/frontend/lib/domain/threads.ts:208` |
| [`isTurnInProgress`](#interface-isTurnInProgress) | constant | ×5 | ×6 | A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. | `src/frontend/lib/domain/threads.ts:112` |
| [`modelRefFor`](#interface-modelRefFor) | function | ×5 | ×7 | `model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without… | `src/frontend/lib/domain/threads.ts:310-313` |
| [`selectableHarnesses`](#interface-selectableHarnesses) | function | ×5 | ×6 | The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their… | `src/frontend/lib/domain/threads.ts:329-331` |
| [`AgentChoice`](#interface-AgentChoice) | type | ×4 | ×9 | An agent a new thread can start with; `source` may hold values this client does not know. | `src/frontend/lib/domain/threads.ts:86` |
| [`Briefing`](#interface-Briefing) | type | ×4 | ×4 | A session's newest report and how many decisions call for the user. | `src/frontend/lib/domain/threads.ts:215` |
| [`PI_HARNESS`](#interface-PI_HARNESS) | constant | ×4 | ×8 | The id of Pi as gigachad runs it, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:316` |
| [`ThreadCommand`](#interface-ThreadCommand) | type | ×4 | ×6 | A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none. | `src/frontend/lib/domain/threads.ts:239` |
| [`ThreadUsage`](#interface-ThreadUsage) | type | ×4 | ×8 | The thread's token and cost sums; `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:68` |
| [`ToolStatusLine`](#interface-ToolStatusLine) | type | ×4 | ×7 | A status line a tool server set on a thread. | `src/frontend/lib/domain/threads.ts:56` |
| [`TurnId`](#interface-TurnId) | type | ×4 | ×9 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`Capability`](#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:25` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:42` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:30` |
| [`PLOT_UI_PART_TOOL`](#interface-PLOT_UI_PART_TOOL) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:380` |
| [`SKILL_CALL`](#interface-SKILL_CALL) | constant | ×3 | ×3 | Matches a text that opens with `$&lt;name>`, whether or not a skill has that name. | `src/frontend/lib/domain/threads.ts:242` |
| [`SessionLogEntry`](#interface-SessionLogEntry) | type | ×3 | ×5 | What a session's agent reported: `status` its bottom line, `done` Markdown; `answeredAt`: when the user next wrote to… | `src/frontend/lib/domain/threads.ts:211` |
| [`ShortenedOutput`](#interface-ShortenedOutput) | interface | ×3 | ×3 | Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. | `src/frontend/lib/domain/threads.ts:123-127` |
| [`SkillSummary`](#interface-SkillSummary) | type | ×3 | ×2 | A skill of the user's library, called as `$&lt;name>`. | `src/frontend/lib/domain/threads.ts:251` |
| [`Subagent`](#interface-Subagent) | type | ×3 | ×7 | A subagent a thread started; a completed one has a report. | `src/frontend/lib/domain/threads.ts:260` |
| [`ThreadContextFold`](#interface-ThreadContextFold) | type | ×3 | ×2 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:166-175` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | type | ×3 | ×3 | What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model. | `src/frontend/lib/domain/threads.ts:77` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | type | ×3 | ×2 | The hits of a search in one thread; a hit's `itemId` is null when the engine names no item. | `src/frontend/lib/domain/threads.ts:236` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×3 | ×7 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:109` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×3 | ×14 | The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is. | `src/frontend/lib/domain/threads.ts:36-38` |
| [`WorkspacePreview`](#interface-WorkspacePreview) | type | ×3 | ×6 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:270` |
| [`codemodeScriptOf`](#interface-codemodeScriptOf) | function | ×3 | ×3 | The script of a codemode call; null for any other call or arguments without a script. | `src/frontend/lib/domain/threads.ts:509-512` |
| [`piCustomText`](#interface-piCustomText) | function | ×3 | ×3 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:539-543` |
| [`AgentIssue`](#interface-AgentIssue) | type | ×2 | ×2 | Why an agent does not work as described; `text` is ready to show. It never blocks a start. | `src/frontend/lib/domain/threads.ts:83` |
| [`CODING_AGENT_NAME`](#interface-CODING_AGENT_NAME) | constant | ×2 | ×4 | The name clients show where no agent was chosen. | `src/frontend/lib/domain/threads.ts:95` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:22` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:40` |
| [`INHERITED_MODEL`](#interface-INHERITED_MODEL) | constant | ×2 | ×2 | The model id a harness lists for its own pick, which names no model. | `src/frontend/lib/domain/threads.ts:319` |
| [`ImageRef`](#interface-ImageRef) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:27` |
| [`Model`](#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:44` |
| [`NestedCallState`](#interface-NestedCallState) | type | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:514` |
| [`NoticeLevel`](#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:29` |
| [`PREVIEW_UI_PART_TOOL`](#interface-PREVIEW_UI_PART_TOOL) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:379` |
| [`SHELL_UI_PART_TOOL`](#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the part a `!` or `!!` run of a thread records. | `src/frontend/lib/domain/threads.ts:351` |
| [`SubagentReport`](#interface-SubagentReport) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:261` |
| [`ThreadBranches`](#interface-ThreadBranches) | type | ×2 | ×3 | The branches a new thread can start from, `current` preselected. | `src/frontend/lib/domain/threads.ts:80` |
| [`ToolNotice`](#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:59-65` |
| [`WIDGET_ERROR_UI_PART_TOOL`](#interface-WIDGET_ERROR_UI_PART_TOOL) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:409` |
| [`WIDGET_UI_PART_TOOL`](#interface-WIDGET_UI_PART_TOOL) | constant | ×2 | ×3 | The tool whose parts are widgets: HTML pages the agent shows the user. | `src/frontend/lib/domain/threads.ts:378` |
| [`filePreviewOf`](#interface-filePreviewOf) | function | ×2 | ×3 |  | `src/frontend/lib/domain/threads.ts:393-397` |
| [`firstNamedModel`](#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:322-324` |
| [`injectedContextLabel`](#interface-injectedContextLabel) | function | ×2 | ×2 | The one line an injected context shows. | `src/frontend/lib/domain/threads.ts:500-503` |
| [`isModelSetByPlace`](#interface-isModelSetByPlace) | function | ×2 | ×2 | Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. | `src/frontend/lib/domain/threads.ts:104-106` |
| [`nestedCallDepths`](#interface-nestedCallDepths) | function | ×2 | ×2 | Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. | `src/frontend/lib/domain/threads.ts:522-526` |
| [`nestedCallState`](#interface-nestedCallState) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:516-519` |
| [`newestWidgets`](#interface-newestWidgets) | function | ×2 | ×2 | The newest version of every widget, by id. | `src/frontend/lib/domain/threads.ts:440-443` |
| [`plotTitleOf`](#interface-plotTitleOf) | function | ×2 | ×2 | The name of the plot a part's content shows, null for any other content. | `src/frontend/lib/domain/threads.ts:383-385` |
| [`poolMessageOf`](#interface-poolMessageOf) | function | ×2 | ×2 | A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other… | `src/frontend/lib/domain/threads.ts:485-497` |
| [`sessionSkillText`](#interface-sessionSkillText) | function | ×2 | ×2 | `text` with a `$&lt;name>` call of a skill only the session itself offers as `/skill:&lt;name>`, how the harness expands it. | `src/frontend/lib/domain/threads.ts:245-248` |
| [`shellRunOf`](#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:365-375` |
| [`shownFiles`](#interface-shownFiles) | function | ×2 | ×2 | The files the agent showed, each with its newest title. | `src/frontend/lib/domain/threads.ts:446-449` |
| [`threadAgentName`](#interface-threadAgentName) | function | ×2 | ×2 | The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an… | `src/frontend/lib/domain/threads.ts:98-101` |
| [`threadTurnKey`](#interface-threadTurnKey) | function | ×2 | ×3 | The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item. | `src/frontend/lib/domain/threads.ts:203-205` |
| [`widgetErrorOf`](#interface-widgetErrorOf) | function | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:418-422` |
| [`widgetOf`](#interface-widgetOf) | function | ×2 | ×3 | The widget version a part's content holds, null for any other content. | `src/frontend/lib/domain/threads.ts:432-437` |
| [`CODEMODE_TOOL`](#interface-CODEMODE_TOOL) | constant | ×1 | ×2 | Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls. | `src/frontend/lib/domain/threads.ts:506` |
| [`ImportedFrom`](#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the thread can only be read. | `src/frontend/lib/domain/threads.ts:233` |
| [`ProcessExit`](#interface-ProcessExit) | interface | ×1 | ×4 | How a background process ended. | `src/frontend/lib/domain/threads.ts:454-461` |
| [`ShellRun`](#interface-ShellRun) | interface | ×1 | ×2 | A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it… | `src/frontend/lib/domain/threads.ts:354-362` |
| [`TERMINAL_UI_PART_TOOL`](#interface-TERMINAL_UI_PART_TOOL) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:451` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:26` |
| [`ThreadActivity`](#interface-ThreadActivity) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:41` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:272-274` |
| [`ThreadConfiguration`](#interface-ThreadConfiguration) | type | ×1 | ×1 | What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's. | `src/frontend/lib/domain/threads.ts:92` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:276-295` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:129-141` |
| [`TurnResult`](#interface-TurnResult) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:28` |
| [`WireContextFold`](#interface-WireContextFold) | type | ×1 | ×1 | A fold of the transcript items `from` to `to`, both included. | `src/frontend/lib/domain/threads.ts:33` |
| [`ZETTELKASTEN_UI_PART_TOOL`](#interface-ZETTELKASTEN_UI_PART_TOOL) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:399` |
| [`branchSyncTitle`](#interface-branchSyncTitle) | function | ×1 | ×1 | One line for the user on the factory's message about changes it merged into the thread's branch. | `src/frontend/lib/domain/threads.ts:529-536` |
| [`choiceOnServedHarness`](#interface-choiceOnServedHarness) | function | ×1 | ×1 | A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/&lt;slug>`, any other is… | `src/frontend/lib/domain/threads.ts:341-348` |
| [`isBrowserTool`](#interface-isBrowserTool) | constant | ×1 | ×4 |  | `src/frontend/lib/domain/threads.ts:146` |
| [`processExitOf`](#interface-processExitOf) | function | ×1 | ×2 | The end a `processExit` part's content holds; null for any other content. | `src/frontend/lib/domain/threads.ts:464-468` |
| [`writtenNoteOf`](#interface-writtenNoteOf) | function | ×1 | ×1 | The zettelkasten note a part's content says was written, null for any other content. | `src/frontend/lib/domain/threads.ts:402-407` |
| [`ShownFilePreview`](#interface-ShownFilePreview) | interface | ×0 | ×0 | A file of the thread's working directory the agent showed, by its absolute path. | `src/frontend/lib/domain/threads.ts:388-391` |
| [`ThreadAgent`](#interface-ThreadAgent) | type | ×0 | ×0 | The agent of a thread; `name` as it was at the thread's start. | `src/frontend/lib/domain/threads.ts:89` |
| [`ThreadWidget`](#interface-ThreadWidget) | interface | ×0 | ×0 | One version of a widget; `widget` is its id in the thread, the newest version counts. | `src/frontend/lib/domain/threads.ts:425-429` |
| [`ThreadWidgetError`](#interface-ThreadWidgetError) | interface | ×0 | ×0 | A script error of a widget; pending until the thread's next message takes it to the agent. | `src/frontend/lib/domain/threads.ts:412-416` |
| [`clampThinking`](#interface-clampThinking) | function | ×0 | ×0 | `level` if `levels` offers it, else medium, else the highest offered; unchanged when `levels` is empty. | `src/frontend/lib/domain/threads.ts:304-307` |

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:178-200` · type · ×19 files · ×85 uses

```ts
export type ThreadItem
```

One item of a transcript as every agent view shows it, whatever harness ran the thread.

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:230` · type · ×18 files · ×44 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it.
- `role` is null for a plain coding thread
- `harnessSessionId` is the harness's own id of the session, null until the harness started it
- `isSupervisor`: it started a factory wave
- `imported` is set for a thread made from an old Pi or OMP session

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:74` · type · ×11 files · ×21 uses

```ts
export type ModelRef
```

The model a thread runs; `thinking` is null for the harness's own level.

<a id="interface-SessionDecision"></a>

**`SessionDecision`** · `src/frontend/lib/domain/threads.ts:213` · type · ×9 files · ×21 uses

```ts
export type SessionDecision
```

What a session's agent left to the user; open until `answeredAt` is set.

<a id="interface-TakenBackMessage"></a>

**`TakenBackMessage`** · `src/frontend/lib/domain/threads.ts:71` · type · ×9 files · ×9 uses

```ts
export type TakenBackMessage
```

A waiting message taken off the queue, to change and send again.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:267` · type · ×9 files · ×26 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in; `follow_up` is what the backend does next by itself.

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:47` · type · ×8 files · ×10 uses

```ts
export type Harness
```

An agent program such as Pi and what it can do; `available` false: it cannot start threads now.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:257` · type · ×8 files · ×11 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:19` · type · ×8 files · ×73 uses

```ts
export type ThreadId
```

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:53` · type · ×7 files · ×14 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go; `estimated` parts are not measured.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:24` · type · ×7 files · ×16 uses

```ts
export type Json
```

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:115-120` · interface · ×7 files · ×14 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-NestedToolCall"></a>

**`NestedToolCall`** · `src/frontend/lib/domain/threads.ts:149-157` · interface · ×5 files · ×7 uses

```ts
export interface NestedToolCall
```

A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept.

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:298` · type · ×5 files · ×8 uses

```ts
export type OpenSecretRequest
```

A secret or passkey an agent asked for, open until the user answers or declines it. For a passkey `name` is the host of the page that asks.

<a id="interface-PasskeyApprovalAnswer"></a>

**`PasskeyApprovalAnswer`** · `src/frontend/lib/domain/threads.ts:299` · type · ×5 files · ×7 uses

```ts
export type PasskeyApprovalAnswer
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:50` · type · ×5 files · ×8 uses

```ts
export type PendingMessage
```

A message to a running thread that the agent has not read yet.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:254` · type · ×5 files · ×4 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end.

<a id="interface-SessionLog"></a>

**`SessionLog`** · `src/frontend/lib/domain/threads.ts:217` · type · ×5 files · ×8 uses

```ts
export type SessionLog
```

Reports newest first, decisions oldest first.

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:264` · type · ×5 files · ×21 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace, null when it has none, and its preview.

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:208` · type · ×5 files · ×13 uses

```ts
export type UiPart
```

Tool output for people, which the agent never reads; `at` is an ISO time.

<a id="interface-isTurnInProgress"></a>

**`isTurnInProgress`** · `src/frontend/lib/domain/threads.ts:112` · constant · ×5 files · ×6 uses

```ts
export const isTurnInProgress
```

A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up.

<a id="interface-modelRefFor"></a>

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:310-313` · function · ×5 files · ×7 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without reasoning.

<a id="interface-selectableHarnesses"></a>

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:329-331` · function · ×5 files · ×6 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their own.

<a id="interface-AgentChoice"></a>

**`AgentChoice`** · `src/frontend/lib/domain/threads.ts:86` · type · ×4 files · ×9 uses

```ts
export type AgentChoice
```

An agent a new thread can start with; `source` may hold values this client does not know.

<a id="interface-Briefing"></a>

**`Briefing`** · `src/frontend/lib/domain/threads.ts:215` · type · ×4 files · ×4 uses

```ts
export type Briefing
```

A session's newest report and how many decisions call for the user.

<a id="interface-PI_HARNESS"></a>

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:316` · constant · ×4 files · ×8 uses

```ts
export const PI_HARNESS
```

The id of Pi as gigachad runs it, loading only what the thread's role lists.

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:239` · type · ×4 files · ×6 uses

```ts
export type ThreadCommand
```

A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none.

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:68` · type · ×4 files · ×8 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums; `costUsd` is null when the harness reports none.

<a id="interface-ToolStatusLine"></a>

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:56` · type · ×4 files · ×7 uses

```ts
export type ToolStatusLine
```

A status line a tool server set on a thread.

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×4 files · ×9 uses

```ts
export type TurnId
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:25` · type · ×3 files · ×4 uses

```ts
export type Capability
```

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:39` · type · ×3 files · ×4 uses

```ts
export type ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:42` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:30` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

<a id="interface-PLOT_UI_PART_TOOL"></a>

**`PLOT_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:380` · constant · ×3 files · ×3 uses

```ts
export const PLOT_UI_PART_TOOL
```

<a id="interface-SKILL_CALL"></a>

**`SKILL_CALL`** · `src/frontend/lib/domain/threads.ts:242` · constant · ×3 files · ×3 uses

```ts
export const SKILL_CALL
```

Matches a text that opens with `$<name>`, whether or not a skill has that name.

<a id="interface-SessionLogEntry"></a>

**`SessionLogEntry`** · `src/frontend/lib/domain/threads.ts:211` · type · ×3 files · ×5 uses

```ts
export type SessionLogEntry
```

What a session's agent reported: `status` its bottom line, `done` Markdown; `answeredAt`: when the user next wrote to it.

<a id="interface-ShortenedOutput"></a>

**`ShortenedOutput`** · `src/frontend/lib/domain/threads.ts:123-127` · interface · ×3 files · ×3 uses

```ts
export interface ShortenedOutput
```

Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is.

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `src/frontend/lib/domain/threads.ts:251` · type · ×3 files · ×2 uses

```ts
export type SkillSummary
```

A skill of the user's library, called as `$<name>`.

<a id="interface-Subagent"></a>

**`Subagent`** · `src/frontend/lib/domain/threads.ts:260` · type · ×3 files · ×7 uses

```ts
export type Subagent
```

A subagent a thread started; a completed one has a report.

<a id="interface-ThreadContextFold"></a>

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:166-175` · type · ×3 files · ×2 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:77` · type · ×3 files · ×3 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:236` · type · ×3 files · ×2 uses

```ts
export type ThreadSearchResult
```

The hits of a search in one thread; a hit's `itemId` is null when the engine names no item.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:109` · type · ×3 files · ×7 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:36-38` · type · ×3 files · ×14 uses

```ts
export type TranscriptItem
```

The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is.

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:270` · type · ×3 files · ×6 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

<a id="interface-codemodeScriptOf"></a>

**`codemodeScriptOf`** · `src/frontend/lib/domain/threads.ts:509-512` · function · ×3 files · ×3 uses

```ts
export function codemodeScriptOf(toolName: string, args: unknown): string | null
```

The script of a codemode call; null for any other call or arguments without a script.

<a id="interface-piCustomText"></a>

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:539-543` · function · ×3 files · ×3 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

<a id="interface-AgentIssue"></a>

**`AgentIssue`** · `src/frontend/lib/domain/threads.ts:83` · type · ×2 files · ×2 uses

```ts
export type AgentIssue
```

Why an agent does not work as described; `text` is ready to show. It never blocks a start.

<a id="interface-CODING_AGENT_NAME"></a>

**`CODING_AGENT_NAME`** · `src/frontend/lib/domain/threads.ts:95` · constant · ×2 files · ×4 uses

```ts
export const CODING_AGENT_NAME
```

The name clients show where no agent was chosen.

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/domain/threads.ts:22` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:40` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

<a id="interface-INHERITED_MODEL"></a>

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:319` · constant · ×2 files · ×2 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for its own pick, which names no model.

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:27` · type · ×2 files · ×2 uses

```ts
export type ImageRef
```

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:44` · type · ×2 files · ×1 uses

```ts
export type Model
```

<a id="interface-NestedCallState"></a>

**`NestedCallState`** · `src/frontend/lib/domain/threads.ts:514` · type · ×2 files · ×3 uses

```ts
export type NestedCallState
```

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:29` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

<a id="interface-PREVIEW_UI_PART_TOOL"></a>

**`PREVIEW_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:379` · constant · ×2 files · ×3 uses

```ts
export const PREVIEW_UI_PART_TOOL
```

<a id="interface-SHELL_UI_PART_TOOL"></a>

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:351` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the part a `!` or `!!` run of a thread records.

<a id="interface-SubagentReport"></a>

**`SubagentReport`** · `src/frontend/lib/domain/threads.ts:261` · type · ×2 files · ×2 uses

```ts
export type SubagentReport
```

<a id="interface-ThreadBranches"></a>

**`ThreadBranches`** · `src/frontend/lib/domain/threads.ts:80` · type · ×2 files · ×3 uses

```ts
export type ThreadBranches
```

The branches a new thread can start from, `current` preselected.

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:59-65` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice; `id` is unique per notice.

<a id="interface-WIDGET_ERROR_UI_PART_TOOL"></a>

**`WIDGET_ERROR_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:409` · constant · ×2 files · ×2 uses

```ts
export const WIDGET_ERROR_UI_PART_TOOL
```

<a id="interface-WIDGET_UI_PART_TOOL"></a>

**`WIDGET_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:378` · constant · ×2 files · ×3 uses

```ts
export const WIDGET_UI_PART_TOOL
```

The tool whose parts are widgets: HTML pages the agent shows the user.

<a id="interface-filePreviewOf"></a>

**`filePreviewOf`** · `src/frontend/lib/domain/threads.ts:393-397` · function · ×2 files · ×3 uses

```ts
export function filePreviewOf(content: unknown): ShownFilePreview | null
```

<a id="interface-firstNamedModel"></a>

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:322-324` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

<a id="interface-injectedContextLabel"></a>

**`injectedContextLabel`** · `src/frontend/lib/domain/threads.ts:500-503` · function · ×2 files · ×2 uses

```ts
export function injectedContextLabel(item: InjectedContextItem): string
```

The one line an injected context shows.

<a id="interface-isModelSetByPlace"></a>

**`isModelSetByPlace`** · `src/frontend/lib/domain/threads.ts:104-106` · function · ×2 files · ×2 uses

```ts
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean
```

Whether the model is set by a place the user's most recently used model does not override: project, agent or thread.

<a id="interface-nestedCallDepths"></a>

**`nestedCallDepths`** · `src/frontend/lib/domain/threads.ts:522-526` · function · ×2 files · ×2 uses

```ts
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number>
```

Each nested call's depth below the row's own call: 0 for a call the row's tool made itself.

<a id="interface-nestedCallState"></a>

**`nestedCallState`** · `src/frontend/lib/domain/threads.ts:516-519` · function · ×2 files · ×2 uses

```ts
export function nestedCallState(call: NestedToolCall): NestedCallState
```

<a id="interface-newestWidgets"></a>

**`newestWidgets`** · `src/frontend/lib/domain/threads.ts:440-443` · function · ×2 files · ×2 uses

```ts
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget>
```

The newest version of every widget, by id.

<a id="interface-plotTitleOf"></a>

**`plotTitleOf`** · `src/frontend/lib/domain/threads.ts:383-385` · function · ×2 files · ×2 uses

```ts
export function plotTitleOf(content: unknown): string | null
```

The name of the plot a part's content shows, null for any other content.

<a id="interface-poolMessageOf"></a>

**`poolMessageOf`** · `src/frontend/lib/domain/threads.ts:485-497` · function · ×2 files · ×2 uses

```ts
export function poolMessageOf(item: InjectedContextItem): { label: string; markdown: string } | null
```

A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other injection.

<a id="interface-sessionSkillText"></a>

**`sessionSkillText`** · `src/frontend/lib/domain/threads.ts:245-248` · function · ×2 files · ×2 uses

```ts
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string
```

`text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it.

<a id="interface-shellRunOf"></a>

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:365-375` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

<a id="interface-shownFiles"></a>

**`shownFiles`** · `src/frontend/lib/domain/threads.ts:446-449` · function · ×2 files · ×2 uses

```ts
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[]
```

The files the agent showed, each with its newest title.

<a id="interface-threadAgentName"></a>

**`threadAgentName`** · `src/frontend/lib/domain/threads.ts:98-101` · function · ×2 files · ×2 uses

```ts
export function threadAgentName(summary: ThreadSummary): string | null
```

The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread).

<a id="interface-threadTurnKey"></a>

**`threadTurnKey`** · `src/frontend/lib/domain/threads.ts:203-205` · function · ×2 files · ×3 uses

```ts
export function threadTurnKey(firstItem: ThreadItem): string
```

The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item.

<a id="interface-widgetErrorOf"></a>

**`widgetErrorOf`** · `src/frontend/lib/domain/threads.ts:418-422` · function · ×2 files · ×2 uses

```ts
export function widgetErrorOf(content: unknown): ThreadWidgetError | null
```

<a id="interface-widgetOf"></a>

**`widgetOf`** · `src/frontend/lib/domain/threads.ts:432-437` · function · ×2 files · ×3 uses

```ts
export function widgetOf(content: unknown): ThreadWidget | null
```

The widget version a part's content holds, null for any other content.

<a id="interface-CODEMODE_TOOL"></a>

**`CODEMODE_TOOL`** · `src/frontend/lib/domain/threads.ts:506` · constant · ×1 files · ×2 uses

```ts
export const CODEMODE_TOOL
```

Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:233` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the thread can only be read.

<a id="interface-ProcessExit"></a>

**`ProcessExit`** · `src/frontend/lib/domain/threads.ts:454-461` · interface · ×1 files · ×4 uses

```ts
export interface ProcessExit
```

How a background process ended.

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:354-362` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it along.

<a id="interface-TERMINAL_UI_PART_TOOL"></a>

**`TERMINAL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:451` · constant · ×1 files · ×2 uses

```ts
export const TERMINAL_UI_PART_TOOL
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:26` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadActivity"></a>

**`ThreadActivity`** · `src/frontend/lib/domain/threads.ts:41` · type · ×1 files · ×1 uses

```ts
export type ThreadActivity
```

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:272-274` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadConfiguration"></a>

**`ThreadConfiguration`** · `src/frontend/lib/domain/threads.ts:92` · type · ×1 files · ×1 uses

```ts
export type ThreadConfiguration
```

What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's.

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:276-295` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:129-141` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:28` · type · ×1 files · ×1 uses

```ts
export type TurnResult
```

<a id="interface-WireContextFold"></a>

**`WireContextFold`** · `src/frontend/lib/domain/threads.ts:33` · type · ×1 files · ×1 uses

```ts
export type WireContextFold
```

A fold of the transcript items `from` to `to`, both included.

<a id="interface-ZETTELKASTEN_UI_PART_TOOL"></a>

**`ZETTELKASTEN_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:399` · constant · ×1 files · ×1 uses

```ts
export const ZETTELKASTEN_UI_PART_TOOL
```

<a id="interface-branchSyncTitle"></a>

**`branchSyncTitle`** · `src/frontend/lib/domain/threads.ts:529-536` · function · ×1 files · ×1 uses

```ts
export function branchSyncTitle(text: string): string
```

One line for the user on the factory's message about changes it merged into the thread's branch.

<a id="interface-choiceOnServedHarness"></a>

**`choiceOnServedHarness`** · `src/frontend/lib/domain/threads.ts:341-348` · function · ×1 files · ×1 uses

```ts
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null
```

A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/<slug>`, any other is unchanged.
Thinking the Pi model does not offer is dropped; null when Pi lists no such model.

<a id="interface-isBrowserTool"></a>

**`isBrowserTool`** · `src/frontend/lib/domain/threads.ts:146` · constant · ×1 files · ×4 uses

```ts
export const isBrowserTool
```

<a id="interface-processExitOf"></a>

**`processExitOf`** · `src/frontend/lib/domain/threads.ts:464-468` · function · ×1 files · ×2 uses

```ts
export function processExitOf(content: unknown): ProcessExit | null
```

The end a `processExit` part's content holds; null for any other content.

<a id="interface-writtenNoteOf"></a>

**`writtenNoteOf`** · `src/frontend/lib/domain/threads.ts:402-407` · function · ×1 files · ×1 uses

```ts
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null
```

The zettelkasten note a part's content says was written, null for any other content.

<a id="interface-ShownFilePreview"></a>

**`ShownFilePreview`** · `src/frontend/lib/domain/threads.ts:388-391` · interface · ×0 files · ×0 uses

```ts
export interface ShownFilePreview
```

A file of the thread's working directory the agent showed, by its absolute path.

<a id="interface-ThreadAgent"></a>

**`ThreadAgent`** · `src/frontend/lib/domain/threads.ts:89` · type · ×0 files · ×0 uses

```ts
export type ThreadAgent
```

The agent of a thread; `name` as it was at the thread's start.

<a id="interface-ThreadWidget"></a>

**`ThreadWidget`** · `src/frontend/lib/domain/threads.ts:425-429` · interface · ×0 files · ×0 uses

```ts
export interface ThreadWidget
```

One version of a widget; `widget` is its id in the thread, the newest version counts.

<a id="interface-ThreadWidgetError"></a>

**`ThreadWidgetError`** · `src/frontend/lib/domain/threads.ts:412-416` · interface · ×0 files · ×0 uses

```ts
export interface ThreadWidgetError
```

A script error of a widget; pending until the thread's next message takes it to the agent.

<a id="interface-clampThinking"></a>

**`clampThinking`** · `src/frontend/lib/domain/threads.ts:304-307` · function · ×0 files · ×0 uses

```ts
export function clampThinking(level: string, levels: string[]): string
```

`level` if `levels` offers it, else medium, else the highest offered; unchanged when `levels` is empty.
