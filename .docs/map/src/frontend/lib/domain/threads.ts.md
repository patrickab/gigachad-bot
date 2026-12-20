# `src/frontend/lib/domain/threads.ts`

Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api) and the thread socket's frames.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)

## Imported by

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/useDocumentChat.ts`](../../features/workbench/useDocumentChat.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../client/api/threads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../client/api/workbench.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](../client/state/liveThread.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](../client/state/sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](../client/state/threadTypes.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](../client/state/transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../client/streams/threadSocket.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSummary`](#interface-ThreadSummary) | type | ×16 | ×54 | A thread as lists and headers show it; `role` is null or absent for a plain coding thread. `imported` is set for a… | `src/frontend/lib/domain/threads.ts:195` |
| [`ThreadItem`](#interface-ThreadItem) | type | ×13 | ×67 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:169-183` |
| [`ModelRef`](#interface-ModelRef) | type | ×7 | ×13 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:145` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×6 | ×9 |  | `src/frontend/lib/domain/threads.ts:20` |
| [`Harness`](#interface-Harness) | type | ×6 | ×12 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it… | `src/frontend/lib/domain/threads.ts:51` |
| [`OutgoingImage`](#interface-OutgoingImage) | type | ×6 | ×8 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:217` |
| [`Json`](#interface-Json) | type | ×5 | ×10 |  | `src/frontend/lib/domain/threads.ts:25` |
| [`ThreadId`](#interface-ThreadId) | type | ×5 | ×41 |  | `src/frontend/lib/domain/threads.ts:18` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×5 | ×6 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:151-154` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×4 | ×8 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:103` |
| [`HarnessUsage`](#interface-HarnessUsage) | type | ×4 | ×4 |  | `src/frontend/lib/domain/threads.ts:111` |
| [`SendMode`](#interface-SendMode) | type | ×4 | ×3 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:214` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:148` |
| [`ThreadUsage`](#interface-ThreadUsage) | type | ×4 | ×6 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. | `src/frontend/lib/domain/threads.ts:106` |
| [`UiPart`](#interface-UiPart) | type | ×4 | ×9 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). `toolCallId`… | `src/frontend/lib/domain/threads.ts:189` |
| [`ContextUsage`](#interface-ContextUsage) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:97-100` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:133-142` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | type | ×3 | ×4 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:237` |
| [`ThreadCommand`](#interface-ThreadCommand) | type | ×3 | ×2 | Narrowed: the schema allows a null `description`, the command menu expects text. | `src/frontend/lib/domain/threads.ts:211` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | type | ×3 | ×3 | Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. | `src/frontend/lib/domain/threads.ts:207` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:23` |
| [`ImageRef`](#interface-ImageRef) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:82-85` |
| [`ImportableSession`](#interface-ImportableSession) | type | ×2 | ×4 | An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.… | `src/frontend/lib/domain/threads.ts:204` |
| [`Model`](#interface-Model) | type | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:48` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×2 | ×5 |  | `src/frontend/lib/domain/threads.ts:87-95` |
| [`TurnId`](#interface-TurnId) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:19` |
| [`Capability`](#interface-Capability) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:27-44` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×1 | ×1 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:121-131` |
| [`ImportedFrom`](#interface-ImportedFrom) | type | ×1 | ×0 | The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on… | `src/frontend/lib/domain/threads.ts:198` |
| [`SecretRequest`](#interface-SecretRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:113-118` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:46` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:219-221` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×5 |  | `src/frontend/lib/domain/threads.ts:223-234` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:156-160` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:109` |
| [`HarnessId`](#interface-HarnessId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:16` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:21` |
| [`ModelId`](#interface-ModelId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:17` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×0 | ×0 | harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. | `src/frontend/lib/domain/threads.ts:54-67` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:77-80` |
| [`TurnUsage`](#interface-TurnUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:69-75` |

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:195` · type · ×16 files · ×54 uses

```ts
export type ThreadSummary
```

A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
`imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:169-183` · type · ×13 files · ×67 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:145` · type · ×7 files · ×13 uses

```ts
export type ModelRef
```

The model a thread runs: harness, model id and thinking level.

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:20` · type · ×6 files · ×9 uses

```ts
export type CheckpointId
```

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:51` · type · ×6 files · ×12 uses

```ts
export type Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now.

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:217` · type · ×6 files · ×8 uses

```ts
export type OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:25` · type · ×5 files · ×10 uses

```ts
export type Json
```

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:18` · type · ×5 files · ×41 uses

```ts
export type ThreadId
```

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:151-154` · interface · ×5 files · ×6 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:103` · type · ×4 files · ×8 uses

```ts
export type Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/frontend/lib/domain/threads.ts:111` · type · ×4 files · ×4 uses

```ts
export type HarnessUsage
```

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:214` · type · ×4 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:148` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:106` · type · ×4 files · ×6 uses

```ts
export type ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none.

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:189` · type · ×4 files · ×9 uses

```ts
export type UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
`toolCallId` is null for output published after its call returned; `at` is an ISO time.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:97-100` · interface · ×3 files · ×4 uses

```ts
export interface ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:133-142` · type · ×3 files · ×4 uses

```ts
export type EngineEvent
```

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:237` · type · ×3 files · ×4 uses

```ts
export type OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:211` · type · ×3 files · ×2 uses

```ts
export type ThreadCommand
```

Narrowed: the schema allows a null `description`, the command menu expects text.

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:207` · type · ×3 files · ×3 uses

```ts
export type ThreadSearchResult
```

Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one.

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/domain/threads.ts:23` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:82-85` · interface · ×2 files · ×2 uses

```ts
export interface ImageRef
```

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/frontend/lib/domain/threads.ts:204` · type · ×2 files · ×4 uses

```ts
export type ImportableSession
```

An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.
`title` is empty when the file names none; `updatedAt` is the ISO time of the file's last change.

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:48` · type · ×2 files · ×2 uses

```ts
export type Model
```

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:87-95` · type · ×2 files · ×5 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:19` · type · ×2 files · ×6 uses

```ts
export type TurnId
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:27-44` · type · ×1 files · ×0 uses

```ts
export type Capability
```

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:121-131` · type · ×1 files · ×1 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:198` · type · ×1 files · ×0 uses

```ts
export type ImportedFrom
```

The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread.

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/frontend/lib/domain/threads.ts:113-118` · interface · ×1 files · ×1 uses

```ts
export interface SecretRequest
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:46` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:219-221` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:223-234` · type · ×1 files · ×5 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:156-160` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:109` · type · ×1 files · ×0 uses

```ts
export type UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/frontend/lib/domain/threads.ts:16` · type · ×0 files · ×0 uses

```ts
export type HarnessId
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/frontend/lib/domain/threads.ts:21` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/frontend/lib/domain/threads.ts:17` · type · ×0 files · ×0 uses

```ts
export type ModelId
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/frontend/lib/domain/threads.ts:54-67` · interface · ×0 files · ×0 uses

```ts
export interface SessionSummary
```

harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:77-80` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/frontend/lib/domain/threads.ts:69-75` · interface · ×0 files · ×0 uses

```ts
export interface TurnUsage
```
