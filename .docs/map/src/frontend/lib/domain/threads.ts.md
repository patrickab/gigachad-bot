# `src/frontend/lib/domain/threads.ts`

Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api) and the thread socket's frames.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)
- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadModelPicker.tsx`](../../features/mobile/thread/ThreadModelPicker.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](../../features/mobile/thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/ShellOutput.tsx`](../../features/pi/ShellOutput.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../../features/pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../../features/pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../../features/pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../client/api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../client/api/workbench.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../client/state/liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](../client/state/sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](../client/state/threadTypes.ts.md)
- [`src/frontend/lib/client/state/threadWorkspace.ts`](../client/state/threadWorkspace.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](../client/state/transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../client/streams/threadSocket.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSummary`](#interface-ThreadSummary) | type | ×16 | ×55 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `harnessSessionId` is the… | `src/frontend/lib/domain/threads.ts:283` |
| [`ThreadItem`](#interface-ThreadItem) | type | ×13 | ×73 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:251-269` |
| [`ModelRef`](#interface-ModelRef) | type | ×9 | ×18 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:205` |
| [`Json`](#interface-Json) | type | ×8 | ×16 |  | `src/frontend/lib/domain/threads.ts:28` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×7 | ×16 | Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured. | `src/frontend/lib/domain/threads.ts:141` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×6 | ×8 |  | `src/frontend/lib/domain/threads.ts:23` |
| [`Harness`](#interface-Harness) | type | ×6 | ×8 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:60` |
| [`OutgoingImage`](#interface-OutgoingImage) | type | ×6 | ×7 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:305` |
| [`ThreadId`](#interface-ThreadId) | type | ×6 | ×49 |  | `src/frontend/lib/domain/threads.ts:21` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×6 | ×9 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:214-217` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:161` |
| [`HarnessUsage`](#interface-HarnessUsage) | type | ×4 | ×4 |  | `src/frontend/lib/domain/threads.ts:169` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | type | ×4 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:338` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×4 | ×5 | A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet. | `src/frontend/lib/domain/threads.ts:138` |
| [`SendMode`](#interface-SendMode) | type | ×4 | ×3 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:302` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:211` |
| [`ThreadUsage`](#interface-ThreadUsage) | type | ×4 | ×6 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:164` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | type | ×4 | ×9 | A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces). | `src/frontend/lib/domain/threads.ts:308` |
| [`ToolStatusLine`](#interface-ToolStatusLine) | type | ×4 | ×7 | A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent. | `src/frontend/lib/domain/threads.ts:144` |
| [`TurnId`](#interface-TurnId) | type | ×4 | ×11 |  | `src/frontend/lib/domain/threads.ts:22` |
| [`UiPart`](#interface-UiPart) | type | ×4 | ×9 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `toolCallId`… | `src/frontend/lib/domain/threads.ts:275` |
| [`Capability`](#interface-Capability) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:30-53` |
| [`ContextUsage`](#interface-ContextUsage) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:155-158` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:191-202` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×3 | ×2 |  | `src/frontend/lib/domain/threads.ts:106-110` |
| [`ThreadCommand`](#interface-ThreadCommand) | type | ×3 | ×2 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:299` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | type | ×3 | ×3 | Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. | `src/frontend/lib/domain/threads.ts:295` |
| [`modelRefFor`](#interface-modelRefFor) | function | ×3 | ×5 | `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without… | `src/frontend/lib/domain/threads.ts:351-354` |
| [`selectableHarnesses`](#interface-selectableHarnesses) | function | ×3 | ×4 | Harnesses a thread may start on or switch to: bare, available, with models. | `src/frontend/lib/domain/threads.ts:371-373` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:26` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×2 | ×2 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:179-189` |
| [`ImageRef`](#interface-ImageRef) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:91-94` |
| [`ImportableSession`](#interface-ImportableSession) | type | ×2 | ×4 | An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.… | `src/frontend/lib/domain/threads.ts:292` |
| [`Model`](#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:57` |
| [`NoticeLevel`](#interface-NoticeLevel) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:112` |
| [`PI_HARNESS`](#interface-PI_HARNESS) | constant | ×2 | ×3 | The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:357` |
| [`SHELL_UI_PART_TOOL`](#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the UI-only part a thread's `!`/`!!` run records. | `src/frontend/lib/domain/threads.ts:378` |
| [`ThreadContextFold`](#interface-ThreadContextFold) | type | ×2 | ×1 | A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. | `src/frontend/lib/domain/threads.ts:234-245` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | type | ×2 | ×6 | The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has. | `src/frontend/lib/domain/threads.ts:311` |
| [`ToolNotice`](#interface-ToolNotice) | interface | ×2 | ×2 | A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice. | `src/frontend/lib/domain/threads.ts:147-153` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:121-135` |
| [`firstNamedModel`](#interface-firstNamedModel) | function | ×2 | ×2 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:363-365` |
| [`piCustomText`](#interface-piCustomText) | function | ×2 | ×2 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:405-409` |
| [`shellRunOf`](#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:392-402` |
| [`INHERITED_MODEL`](#interface-INHERITED_MODEL) | constant | ×1 | ×1 | The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by… | `src/frontend/lib/domain/threads.ts:360` |
| [`ImportedFrom`](#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on… | `src/frontend/lib/domain/threads.ts:286` |
| [`SecretRequest`](#interface-SecretRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:171-176` |
| [`ShellRun`](#interface-ShellRun) | interface | ×1 | ×2 | A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). | `src/frontend/lib/domain/threads.ts:381-389` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:55` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:316-318` |
| [`ThreadDefaults`](#interface-ThreadDefaults) | type | ×1 | ×1 | What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. | `src/frontend/lib/domain/threads.ts:208` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:320-335` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:219-223` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:167` |
| [`WorkspacePreview`](#interface-WorkspacePreview) | type | ×1 | ×1 | A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the… | `src/frontend/lib/domain/threads.ts:314` |
| [`HarnessId`](#interface-HarnessId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:19` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:24` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `src/frontend/lib/domain/threads.ts:97` |
| [`ModelId`](#interface-ModelId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`Notice`](#interface-Notice) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:114-119` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×0 | ×0 | harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. | `src/frontend/lib/domain/threads.ts:63-76` |
| [`StatusLine`](#interface-StatusLine) | interface | ×0 | ×0 | `text: null`: the line with this `key` is cleared. | `src/frontend/lib/domain/threads.ts:100-104` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:86-89` |
| [`TurnUsage`](#interface-TurnUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:78-84` |
| [`clampThinking`](#interface-clampThinking) | function | ×0 | ×0 | `level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns… | `src/frontend/lib/domain/threads.ts:345-348` |

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:283` · type · ×16 files · ×55 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
thread's work under it.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:251-269` · type · ×13 files · ×73 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:205` · type · ×9 files · ×18 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:28` · type · ×8 files · ×16 uses

```ts
export type Json
```

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/frontend/lib/domain/threads.ts:141` · type · ×7 files · ×16 uses

```ts
export type ContextBreakdown
```

Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured.

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:23` · type · ×6 files · ×8 uses

```ts
export type CheckpointId
```

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:60` · type · ×6 files · ×8 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:305` · type · ×6 files · ×7 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:21` · type · ×6 files · ×49 uses

```ts
export type ThreadId
```

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:214-217` · interface · ×6 files · ×9 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:161` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/frontend/lib/domain/threads.ts:169` · type · ×4 files · ×4 uses

```ts
export type HarnessUsage
```

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:338` · type · ×4 files · ×5 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/frontend/lib/domain/threads.ts:138` · type · ×4 files · ×5 uses

```ts
export type PendingMessage
```

A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:302` · type · ×4 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:211` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:164` · type · ×4 files · ×6 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/frontend/lib/domain/threads.ts:308` · type · ×4 files · ×9 uses

```ts
export type ThreadWorkspaceState
```

A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces).

<a id="interface-ToolStatusLine"></a>

**`ToolStatusLine`** · `src/frontend/lib/domain/threads.ts:144` · type · ×4 files · ×7 uses

```ts
export type ToolStatusLine
```

A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent.

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:22` · type · ×4 files · ×11 uses

```ts
export type TurnId
```

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:275` · type · ×4 files · ×9 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`toolCallId` is null for output published after its call returned; `at` is an ISO time.

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:30-53` · type · ×3 files · ×4 uses

```ts
export type Capability
```

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:155-158` · interface · ×3 files · ×4 uses

```ts
export interface ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:191-202` · type · ×3 files · ×5 uses

```ts
export type EngineEvent
```

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/frontend/lib/domain/threads.ts:106-110` · type · ×3 files · ×2 uses

```ts
export type NoticeAction
```

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:299` · type · ×3 files · ×2 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:295` · type · ×3 files · ×3 uses

```ts
export type ThreadSearchResult
```

Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one.

<a id="interface-modelRefFor"></a>

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:351-354` · function · ×3 files · ×5 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without reasoning.

<a id="interface-selectableHarnesses"></a>

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:371-373` · function · ×3 files · ×4 uses

```ts
export function selectableHarnesses(harnesses: Harness[]): Harness[]
```

Harnesses a thread may start on or switch to: bare, available, with models.

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/domain/threads.ts:26` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:179-189` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:91-94` · interface · ×2 files · ×2 uses

```ts
export interface ImageRef
```

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/frontend/lib/domain/threads.ts:292` · type · ×2 files · ×4 uses

```ts
export type ImportableSession
```

An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.
`title` is empty when the file names none; `updatedAt` is the ISO time of the file's last change.

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:57` · type · ×2 files · ×1 uses

```ts
export type Model
```

<a id="interface-NoticeLevel"></a>

**`NoticeLevel`** · `src/frontend/lib/domain/threads.ts:112` · type · ×2 files · ×1 uses

```ts
export type NoticeLevel
```

<a id="interface-PI_HARNESS"></a>

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:357` · constant · ×2 files · ×3 uses

```ts
export const PI_HARNESS
```

The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists.

<a id="interface-SHELL_UI_PART_TOOL"></a>

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:378` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the UI-only part a thread's `!`/`!!` run records.

<a id="interface-ThreadContextFold"></a>

**`ThreadContextFold`** · `src/frontend/lib/domain/threads.ts:234-245` · type · ×2 files · ×1 uses

```ts
export type ThreadContextFold
```

A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first.

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/lib/domain/threads.ts:311` · type · ×2 files · ×6 uses

```ts
export type ThreadWorkspace
```

The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has.

<a id="interface-ToolNotice"></a>

**`ToolNotice`** · `src/frontend/lib/domain/threads.ts:147-153` · interface · ×2 files · ×2 uses

```ts
export interface ToolNotice
```

A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:121-135` · type · ×2 files · ×6 uses

```ts
export type TranscriptItem
```

<a id="interface-firstNamedModel"></a>

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:363-365` · function · ×2 files · ×2 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

<a id="interface-piCustomText"></a>

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:405-409` · function · ×2 files · ×2 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

<a id="interface-shellRunOf"></a>

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:392-402` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

<a id="interface-INHERITED_MODEL"></a>

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:360` · constant · ×1 files · ×1 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:286` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread.

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/frontend/lib/domain/threads.ts:171-176` · interface · ×1 files · ×1 uses

```ts
export interface SecretRequest
```

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:381-389` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands").

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:55` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:316-318` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadDefaults"></a>

**`ThreadDefaults`** · `src/frontend/lib/domain/threads.ts:208` · type · ×1 files · ×1 uses

```ts
export type ThreadDefaults
```

What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`.

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:320-335` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:219-223` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:167` · type · ×1 files · ×0 uses

```ts
export type UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

<a id="interface-WorkspacePreview"></a>

**`WorkspacePreview`** · `src/frontend/lib/domain/threads.ts:314` · type · ×1 files · ×1 uses

```ts
export type WorkspacePreview
```

A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window.

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/frontend/lib/domain/threads.ts:19` · type · ×0 files · ×0 uses

```ts
export type HarnessId
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/frontend/lib/domain/threads.ts:24` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `src/frontend/lib/domain/threads.ts:97` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-ModelId"></a>

**`ModelId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×0 files · ×0 uses

```ts
export type ModelId
```

<a id="interface-Notice"></a>

**`Notice`** · `src/frontend/lib/domain/threads.ts:114-119` · interface · ×0 files · ×0 uses

```ts
export interface Notice
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/frontend/lib/domain/threads.ts:63-76` · interface · ×0 files · ×0 uses

```ts
export interface SessionSummary
```

harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`.

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/frontend/lib/domain/threads.ts:100-104` · interface · ×0 files · ×0 uses

```ts
export interface StatusLine
```

`text: null`: the line with this `key` is cleared.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:86-89` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/frontend/lib/domain/threads.ts:78-84` · interface · ×0 files · ×0 uses

```ts
export interface TurnUsage
```

<a id="interface-clampThinking"></a>

**`clampThinking`** · `src/frontend/lib/domain/threads.ts:345-348` · function · ×0 files · ×0 uses

```ts
export function clampThinking(level: string, levels: string[]): string
```

`level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns thinking off).
