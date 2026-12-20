# `src/frontend/lib/domain/threads.ts`

Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api).

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/threads/SecretRequestCard.tsx`](../../features/threads/SecretRequestCard.tsx.md)
- [`src/frontend/features/threads/liveThread.ts`](../../features/threads/liveThread.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadSocket.ts`](../../features/threads/threadSocket.ts.md)
- [`src/frontend/features/threads/transcript.ts`](../../features/threads/transcript.ts.md)
- [`src/frontend/features/threads/types.ts`](../../features/threads/types.ts.md)
- [`src/frontend/features/threads/useThreadSecrets.ts`](../../features/threads/useThreadSecrets.ts.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/useDocumentChat.ts`](../../features/workbench/useDocumentChat.ts.md)
- [`src/frontend/lib/backend/api/threads.ts`](../backend/api/threads.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](../backend/api/workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSummary`](#interface-ThreadSummary) | interface | ×15 | ×53 |  | `src/frontend/lib/domain/threads.ts:223-239` |
| [`ThreadItem`](#interface-ThreadItem) | type | ×13 | ×65 | The engine-neutral transcript item every agent view renders (contract thread-view). | `src/frontend/lib/domain/threads.ts:196-210` |
| [`ModelRef`](#interface-ModelRef) | interface | ×7 | ×14 | The model a thread runs: harness, model id and thinking level. | `src/frontend/lib/domain/threads.ts:168-172` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×6 | ×9 |  | `src/frontend/lib/domain/threads.ts:13` |
| [`OutgoingImage`](#interface-OutgoingImage) | interface | ×6 | ×8 | An image the user attaches to a message, its bytes base64-encoded. | `src/frontend/lib/domain/threads.ts:277-280` |
| [`Harness`](#interface-Harness) | interface | ×5 | ×13 | An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI. | `src/frontend/lib/domain/threads.ts:49-57` |
| [`Json`](#interface-Json) | type | ×5 | ×10 |  | `src/frontend/lib/domain/threads.ts:18` |
| [`ThreadId`](#interface-ThreadId) | type | ×5 | ×41 |  | `src/frontend/lib/domain/threads.ts:11` |
| [`ThreadImage`](#interface-ThreadImage) | interface | ×5 | ×6 | An image a transcript item shows, `url` under `/api/threads`. | `src/frontend/lib/domain/threads.ts:178-181` |
| [`Checkpoint`](#interface-Checkpoint) | interface | ×4 | ×9 | The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. | `src/frontend/lib/domain/threads.ts:109-113` |
| [`SendMode`](#interface-SendMode) | type | ×4 | ×3 | `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. | `src/frontend/lib/domain/threads.ts:274` |
| [`ThreadStatus`](#interface-ThreadStatus) | type | ×4 | ×9 | `waiting`: a dialog or secret request is open. | `src/frontend/lib/domain/threads.ts:175` |
| [`UiPart`](#interface-UiPart) | interface | ×4 | ×9 | Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread"). | `src/frontend/lib/domain/threads.ts:213-221` |
| [`ContextUsage`](#interface-ContextUsage) | interface | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:103-106` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×3 | ×4 |  | `src/frontend/lib/domain/threads.ts:156-165` |
| [`HarnessUsage`](#interface-HarnessUsage) | interface | ×3 | ×5 |  | `src/frontend/lib/domain/threads.ts:131-134` |
| [`OpenSecretRequest`](#interface-OpenSecretRequest) | interface | ×3 | ×5 | A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the… | `src/frontend/lib/domain/threads.ts:300-306` |
| [`ThreadCommand`](#interface-ThreadCommand) | interface | ×3 | ×3 | A harness command (Pi `/compact`, extension commands). | `src/frontend/lib/domain/threads.ts:267-271` |
| [`ThreadSearchResult`](#interface-ThreadSearchResult) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/threads.ts:261-264` |
| [`ThreadUsage`](#interface-ThreadUsage) | interface | ×3 | ×5 | The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none. | `src/frontend/lib/domain/threads.ts:116-122` |
| [`Cursor`](#interface-Cursor) | type | ×2 | ×1 | Opaque resume point of an event stream: subscribing with it replays every event after it. | `src/frontend/lib/domain/threads.ts:16` |
| [`ImageRef`](#interface-ImageRef) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:88-91` |
| [`ImportableSession`](#interface-ImportableSession) | interface | ×2 | ×5 | An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread. | `src/frontend/lib/domain/threads.ts:250-259` |
| [`Model`](#interface-Model) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/threads.ts:41-46` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×2 | ×5 |  | `src/frontend/lib/domain/threads.ts:93-101` |
| [`TurnId`](#interface-TurnId) | type | ×2 | ×6 |  | `src/frontend/lib/domain/threads.ts:12` |
| [`Capability`](#interface-Capability) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:20-37` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×1 | ×1 | `kind` input covers Pi's editor dialog too (`multiline`). | `src/frontend/lib/domain/threads.ts:144-154` |
| [`ImportedFrom`](#interface-ImportedFrom) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:241-247` |
| [`SecretRequest`](#interface-SecretRequest) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:136-141` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:39` |
| [`ThreadClientFrame`](#interface-ThreadClientFrame) | type | ×1 | ×1 |  | `src/frontend/lib/domain/threads.ts:282-284` |
| [`ThreadServerFrame`](#interface-ThreadServerFrame) | type | ×1 | ×2 |  | `src/frontend/lib/domain/threads.ts:286-297` |
| [`ToolResult`](#interface-ToolResult) | interface | ×1 | ×0 |  | `src/frontend/lib/domain/threads.ts:183-187` |
| [`UsageMeter`](#interface-UsageMeter) | interface | ×1 | ×0 | One quota meter of a harness; `resetsAt` is an ISO time. | `src/frontend/lib/domain/threads.ts:125-129` |
| [`HarnessId`](#interface-HarnessId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:9` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:14` |
| [`ModelId`](#interface-ModelId) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:10` |
| [`SessionSummary`](#interface-SessionSummary) | interface | ×0 | ×0 | harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. | `src/frontend/lib/domain/threads.ts:60-73` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:83-86` |
| [`TurnUsage`](#interface-TurnUsage) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/threads.ts:75-81` |

<a id="interface-ThreadSummary"></a>

**`ThreadSummary`** · `src/frontend/lib/domain/threads.ts:223-239` · interface · ×15 files · ×53 uses

```ts
export interface ThreadSummary
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `src/frontend/lib/domain/threads.ts:196-210` · type · ×13 files · ×65 uses

```ts
export type ThreadItem
```

The engine-neutral transcript item every agent view renders (contract thread-view).

<a id="interface-ModelRef"></a>

**`ModelRef`** · `src/frontend/lib/domain/threads.ts:168-172` · interface · ×7 files · ×14 uses

```ts
export interface ModelRef
```

The model a thread runs: harness, model id and thinking level.

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/frontend/lib/domain/threads.ts:13` · type · ×6 files · ×9 uses

```ts
export type CheckpointId
```

<a id="interface-OutgoingImage"></a>

**`OutgoingImage`** · `src/frontend/lib/domain/threads.ts:277-280` · interface · ×6 files · ×8 uses

```ts
export interface OutgoingImage
```

An image the user attaches to a message, its bytes base64-encoded.

<a id="interface-Harness"></a>

**`Harness`** · `src/frontend/lib/domain/threads.ts:49-57` · interface · ×5 files · ×13 uses

```ts
export interface Harness
```

An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI.

<a id="interface-Json"></a>

**`Json`** · `src/frontend/lib/domain/threads.ts:18` · type · ×5 files · ×10 uses

```ts
export type Json
```

<a id="interface-ThreadId"></a>

**`ThreadId`** · `src/frontend/lib/domain/threads.ts:11` · type · ×5 files · ×41 uses

```ts
export type ThreadId
```

<a id="interface-ThreadImage"></a>

**`ThreadImage`** · `src/frontend/lib/domain/threads.ts:178-181` · interface · ×5 files · ×6 uses

```ts
export interface ThreadImage
```

An image a transcript item shows, `url` under `/api/threads`.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/frontend/lib/domain/threads.ts:109-113` · interface · ×4 files · ×9 uses

```ts
export interface Checkpoint
```

The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one.

<a id="interface-SendMode"></a>

**`SendMode`** · `src/frontend/lib/domain/threads.ts:274` · type · ×4 files · ×3 uses

```ts
export type SendMode
```

`prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end.

<a id="interface-ThreadStatus"></a>

**`ThreadStatus`** · `src/frontend/lib/domain/threads.ts:175` · type · ×4 files · ×9 uses

```ts
export type ThreadStatus
```

`waiting`: a dialog or secret request is open.

<a id="interface-UiPart"></a>

**`UiPart`** · `src/frontend/lib/domain/threads.ts:213-221` · interface · ×4 files · ×9 uses

```ts
export interface UiPart
```

Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/frontend/lib/domain/threads.ts:103-106` · interface · ×3 files · ×4 uses

```ts
export interface ContextUsage
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/frontend/lib/domain/threads.ts:156-165` · type · ×3 files · ×4 uses

```ts
export type EngineEvent
```

<a id="interface-HarnessUsage"></a>

**`HarnessUsage`** · `src/frontend/lib/domain/threads.ts:131-134` · interface · ×3 files · ×5 uses

```ts
export interface HarnessUsage
```

<a id="interface-OpenSecretRequest"></a>

**`OpenSecretRequest`** · `src/frontend/lib/domain/threads.ts:300-306` · interface · ×3 files · ×5 uses

```ts
export interface OpenSecretRequest
```

A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's).

<a id="interface-ThreadCommand"></a>

**`ThreadCommand`** · `src/frontend/lib/domain/threads.ts:267-271` · interface · ×3 files · ×3 uses

```ts
export interface ThreadCommand
```

A harness command (Pi `/compact`, extension commands).

<a id="interface-ThreadSearchResult"></a>

**`ThreadSearchResult`** · `src/frontend/lib/domain/threads.ts:261-264` · interface · ×3 files · ×3 uses

```ts
export interface ThreadSearchResult
```

<a id="interface-ThreadUsage"></a>

**`ThreadUsage`** · `src/frontend/lib/domain/threads.ts:116-122` · interface · ×3 files · ×5 uses

```ts
export interface ThreadUsage
```

The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null when the harness reports none.

<a id="interface-Cursor"></a>

**`Cursor`** · `src/frontend/lib/domain/threads.ts:16` · type · ×2 files · ×1 uses

```ts
export type Cursor
```

Opaque resume point of an event stream: subscribing with it replays every event after it.

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/frontend/lib/domain/threads.ts:88-91` · interface · ×2 files · ×2 uses

```ts
export interface ImageRef
```

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/frontend/lib/domain/threads.ts:250-259` · interface · ×2 files · ×5 uses

```ts
export interface ImportableSession
```

An interactive Pi or OMP session file not imported yet (contract pi-tab-threads); `importSession` makes it a thread.

<a id="interface-Model"></a>

**`Model`** · `src/frontend/lib/domain/threads.ts:41-46` · interface · ×2 files · ×2 uses

```ts
export interface Model
```

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/frontend/lib/domain/threads.ts:93-101` · type · ×2 files · ×5 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/frontend/lib/domain/threads.ts:12` · type · ×2 files · ×6 uses

```ts
export type TurnId
```

<a id="interface-Capability"></a>

**`Capability`** · `src/frontend/lib/domain/threads.ts:20-37` · type · ×1 files · ×0 uses

```ts
export type Capability
```

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/frontend/lib/domain/threads.ts:144-154` · type · ×1 files · ×1 uses

```ts
export type DialogRequest
```

`kind` input covers Pi's editor dialog too (`multiline`).

<a id="interface-ImportedFrom"></a>

**`ImportedFrom`** · `src/frontend/lib/domain/threads.ts:241-247` · interface · ×1 files · ×0 uses

```ts
export interface ImportedFrom
```

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/frontend/lib/domain/threads.ts:136-141` · interface · ×1 files · ×1 uses

```ts
export interface SecretRequest
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/frontend/lib/domain/threads.ts:39` · type · ×1 files · ×0 uses

```ts
export type ThinkingLevel
```

<a id="interface-ThreadClientFrame"></a>

**`ThreadClientFrame`** · `src/frontend/lib/domain/threads.ts:282-284` · type · ×1 files · ×1 uses

```ts
export type ThreadClientFrame
```

<a id="interface-ThreadServerFrame"></a>

**`ThreadServerFrame`** · `src/frontend/lib/domain/threads.ts:286-297` · type · ×1 files · ×2 uses

```ts
export type ThreadServerFrame
```

<a id="interface-ToolResult"></a>

**`ToolResult`** · `src/frontend/lib/domain/threads.ts:183-187` · interface · ×1 files · ×0 uses

```ts
export interface ToolResult
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/frontend/lib/domain/threads.ts:125-129` · interface · ×1 files · ×0 uses

```ts
export interface UsageMeter
```

One quota meter of a harness; `resetsAt` is an ISO time.

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/frontend/lib/domain/threads.ts:9` · type · ×0 files · ×0 uses

```ts
export type HarnessId
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/frontend/lib/domain/threads.ts:14` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/frontend/lib/domain/threads.ts:10` · type · ×0 files · ×0 uses

```ts
export type ModelId
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/frontend/lib/domain/threads.ts:60-73` · interface · ×0 files · ×0 uses

```ts
export interface SessionSummary
```

harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/frontend/lib/domain/threads.ts:83-86` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/frontend/lib/domain/threads.ts:75-81` · interface · ×0 files · ×0 uses

```ts
export interface TurnUsage
```
