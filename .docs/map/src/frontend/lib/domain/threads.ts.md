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
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](../../features/pi/useThreadContextBreakdown.ts.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](../../hooks/useDocumentChat.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../client/api/workbench.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../client/state/liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](../client/state/sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](../client/state/threadTypes.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](../client/state/transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../client/streams/threadSocket.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSummary`](#interface-ThreadSummary) | type | ×16 | ×54 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `imported` is set for a… | `src/frontend/lib/domain/threads.ts:198` |
| [`ThreadItem`](#interface-ThreadItem) | type | ×14 | ×70 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:172-186` |
| [`ModelRef`](#interface-ModelRef) | type | ×9 | ×18 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:148` |
| [`Json`](#interface-Json) | type | ×8 | ×16 |  | `src/frontend/lib/domain/threads.ts:28` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×6 | ×9 |  | `src/frontend/lib/domain/threads.ts:23` |
| [`Harness`](#interface-Harness) | type | ×6 | ×9 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:54` |
| [`OutgoingImage`](#interface-OutgoingImage) | type | ×6 | ×8 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:220` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×6 | ×9 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:154-157` |
| [`ThreadId`](#interface-ThreadId) | type | ×5 | ×41 |  | `src/frontend/lib/domain/threads.ts:21` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:106` |
| [`HarnessUsage`](#interface-HarnessUsage) | type | ×4 | ×4 |  | `src/frontend/lib/domain/threads.ts:114` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | type | ×4 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:240` |
| [`SendMode`](#interface-SendMode) | type | ×4 | ×3 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:217` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:151` |
| [`ThreadUsage`](#interface-ThreadUsage) | type | ×4 | ×6 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:109` |
| [`UiPart`](#interface-UiPart) | type | ×4 | ×9 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `toolCallId`… | `src/frontend/lib/domain/threads.ts:192` |
| [`ContextUsage`](#interface-ContextUsage) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:100-103` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:136-145` |
| [`PI_HARNESS`](#interface-PI_HARNESS) | constant | ×3 | ×5 | The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. | `src/frontend/lib/domain/threads.ts:259` |
| [`ThreadCommand`](#interface-ThreadCommand) | type | ×3 | ×2 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:214` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | type | ×3 | ×3 | Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. | `src/frontend/lib/domain/threads.ts:210` |
| [`modelRefFor`](#interface-modelRefFor) | function | ×3 | ×6 | `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without… | `src/frontend/lib/domain/threads.ts:253-256` |
| [`selectableHarnesses`](#interface-selectableHarnesses) | function | ×3 | ×4 | Harnesses a thread may start on or switch to: bare, available, with models. | `src/frontend/lib/domain/threads.ts:273-275` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:26` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×2 | ×2 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:124-134` |
| [`ImageRef`](#interface-ImageRef) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:85-88` |
| [`ImportableSession`](#interface-ImportableSession) | type | ×2 | ×4 | An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.… | `src/frontend/lib/domain/threads.ts:207` |
| [`Model`](#interface-Model) | type | ×2 | ×1 |  | `src/frontend/lib/domain/threads.ts:51` |
| [`SHELL_UI_PART_TOOL`](#interface-SHELL_UI_PART_TOOL) | constant | ×2 | ×2 | The tool name of the UI-only part a thread's `!`/`!!` run records. | `src/frontend/lib/domain/threads.ts:280` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:90-98` |
| [`TurnId`](#interface-TurnId) | type | ×2 | ×7 |  | `src/frontend/lib/domain/threads.ts:22` |
| [`firstNamedModel`](#interface-firstNamedModel) | function | ×2 | ×4 | A harness's first model that names a model, else its first. | `src/frontend/lib/domain/threads.ts:265-267` |
| [`piCustomText`](#interface-piCustomText) | function | ×2 | ×2 | The text of a Pi custom message's `content`: a string, or the text blocks of a block list. | `src/frontend/lib/domain/threads.ts:307-311` |
| [`shellRunOf`](#interface-shellRunOf) | function | ×2 | ×2 | The run a `shell` part's content holds; null for content without a command. | `src/frontend/lib/domain/threads.ts:294-304` |
| [`Capability`](#interface-Capability) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:30-47` |
| [`INHERITED_MODEL`](#interface-INHERITED_MODEL) | constant | ×1 | ×1 | The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by… | `src/frontend/lib/domain/threads.ts:262` |
| [`ImportedFrom`](#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on… | `src/frontend/lib/domain/threads.ts:201` |
| [`SecretRequest`](#interface-SecretRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:116-121` |
| [`ShellRun`](#interface-ShellRun) | interface | ×1 | ×2 | A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). | `src/frontend/lib/domain/threads.ts:283-291` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:49` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:222-224` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:226-237` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:159-163` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:112` |
| [`HarnessId`](#interface-HarnessId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:19` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:24` |
| [`ModelId`](#interface-ModelId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×0 | ×0 | harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. | `src/frontend/lib/domain/threads.ts:57-70` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:80-83` |
| [`TurnUsage`](#interface-TurnUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:72-78` |
| [`clampThinking`](#interface-clampThinking) | function | ×0 | ×0 | `level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns… | `src/frontend/lib/domain/threads.ts:247-250` |

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:198` · type · ×16 files · ×54 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:172-186` · type · ×14 files · ×70 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:148` · type · ×9 files · ×18 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:28` · type · ×8 files · ×16 uses

```ts
export type Json
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:23` · type · ×6 files · ×9 uses

```ts
export type CheckpointId
```

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:54` · type · ×6 files · ×9 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:220` · type · ×6 files · ×8 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:154-157` · interface · ×6 files · ×9 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:21` · type · ×5 files · ×41 uses

```ts
export type ThreadId
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:106` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/frontend/lib/domain/threads.ts:114` · type · ×4 files · ×4 uses

```ts
export type HarnessUsage
```

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:240` · type · ×4 files · ×5 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:217` · type · ×4 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:151` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:109` · type · ×4 files · ×6 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:192` · type · ×4 files · ×9 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`toolCallId` is null for output published after its call returned; `at` is an ISO time.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:100-103` · interface · ×3 files · ×4 uses

```ts
export interface ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:136-145` · type · ×3 files · ×4 uses

```ts
export type EngineEvent
```

<a id="interface-PI_HARNESS"></a>

**`PI_HARNESS`** · `src/frontend/lib/domain/threads.ts:259` · constant · ×3 files · ×5 uses

```ts
export const PI_HARNESS
```

The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists.

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:214` · type · ×3 files · ×2 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:210` · type · ×3 files · ×3 uses

```ts
export type ThreadSearchResult
```

Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one.

<a id="interface-modelRefFor"></a>

**`modelRefFor`** · `src/frontend/lib/domain/threads.ts:253-256` · function · ×3 files · ×6 uses

```ts
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef
```

`model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without reasoning.

<a id="interface-selectableHarnesses"></a>

**`selectableHarnesses`** · `src/frontend/lib/domain/threads.ts:273-275` · function · ×3 files · ×4 uses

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

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:124-134` · type · ×2 files · ×2 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:85-88` · interface · ×2 files · ×2 uses

```ts
export interface ImageRef
```

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/frontend/lib/domain/threads.ts:207` · type · ×2 files · ×4 uses

```ts
export type ImportableSession
```

An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.
`title` is empty when the file names none; `updatedAt` is the ISO time of the file's last change.

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:51` · type · ×2 files · ×1 uses

```ts
export type Model
```

<a id="interface-SHELL_UI_PART_TOOL"></a>

**`SHELL_UI_PART_TOOL`** · `src/frontend/lib/domain/threads.ts:280` · constant · ×2 files · ×2 uses

```ts
export const SHELL_UI_PART_TOOL
```

The tool name of the UI-only part a thread's `!`/`!!` run records.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:90-98` · type · ×2 files · ×6 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:22` · type · ×2 files · ×7 uses

```ts
export type TurnId
```

<a id="interface-firstNamedModel"></a>

**`firstNamedModel`** · `src/frontend/lib/domain/threads.ts:265-267` · function · ×2 files · ×4 uses

```ts
export function firstNamedModel(harness: Harness): Model | undefined
```

A harness's first model that names a model, else its first.

<a id="interface-piCustomText"></a>

**`piCustomText`** · `src/frontend/lib/domain/threads.ts:307-311` · function · ×2 files · ×2 uses

```ts
export function piCustomText(content: unknown): string
```

The text of a Pi custom message's `content`: a string, or the text blocks of a block list.

<a id="interface-shellRunOf"></a>

**`shellRunOf`** · `src/frontend/lib/domain/threads.ts:294-304` · function · ×2 files · ×2 uses

```ts
export function shellRunOf(content: unknown): ShellRun | null
```

The run a `shell` part's content holds; null for content without a command.

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:30-47` · type · ×1 files · ×0 uses

```ts
export type Capability
```

<a id="interface-INHERITED_MODEL"></a>

**`INHERITED_MODEL`** · `src/frontend/lib/domain/threads.ts:262` · constant · ×1 files · ×1 uses

```ts
export const INHERITED_MODEL
```

The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself.

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:201` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread.

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/frontend/lib/domain/threads.ts:116-121` · interface · ×1 files · ×1 uses

```ts
export interface SecretRequest
```

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/frontend/lib/domain/threads.ts:283-291` · interface · ×1 files · ×2 uses

```ts
export interface ShellRun
```

A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands").

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:49` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:222-224` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:226-237` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:159-163` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:112` · type · ×1 files · ×0 uses

```ts
export type UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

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

<a id="interface-ModelId"></a>

**`ModelId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×0 files · ×0 uses

```ts
export type ModelId
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/frontend/lib/domain/threads.ts:57-70` · interface · ×0 files · ×0 uses

```ts
export interface SessionSummary
```

harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:80-83` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/frontend/lib/domain/threads.ts:72-78` · interface · ×0 files · ×0 uses

```ts
export interface TurnUsage
```

<a id="interface-clampThinking"></a>

**`clampThinking`** · `src/frontend/lib/domain/threads.ts:247-250` · function · ×0 files · ×0 uses

```ts
export function clampThinking(level: string, levels: string[]): string
```

`level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns thinking off).
