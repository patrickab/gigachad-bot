# `src/contract.ts`

The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError. Provides:…

## Directory

- [`src/`](../src.md)

## Imported by

- [`src/index.ts`](index.ts.md)
- [`src/roles/loadRole.ts`](roles/loadRole.ts.md)
- [`src/roles/role.ts`](roles/role.ts.md)
- [`src/roles/runRole.ts`](roles/runRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessId`](#interface-HarnessId) | type | ×3 | ×5 |  | `src/contract.ts:9` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×2 | ×5 |  | `src/contract.ts:68` |
| [`Json`](#interface-Json) | type | ×2 | ×2 |  | `src/contract.ts:17` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×2 | ×4 |  | `src/contract.ts:18` |
| [`McpServer`](#interface-McpServer) | type | ×2 | ×4 |  | `src/contract.ts:69-72` |
| [`ModelId`](#interface-ModelId) | type | ×2 | ×3 |  | `src/contract.ts:10` |
| [`SessionId`](#interface-SessionId) | type | ×2 | ×3 |  | `src/contract.ts:11` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×2 | ×4 |  | `src/contract.ts:62` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×1 | ×1 |  | `src/contract.ts:73-83` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `src/contract.ts:30-47` |
| [`ContextBlock`](#interface-ContextBlock) | type | ×1 | ×1 |  | `src/contract.ts:103` |
| [`Engine`](#interface-Engine) | interface | ×1 | ×4 |  | `src/contract.ts:148-194` |
| [`EngineError`](#interface-EngineError) | class | ×1 | ×2 | The only error an engine operation rejects with; `capability` is set for `unsupported`. | `src/contract.ts:50-60` |
| [`Harness`](#interface-Harness) | type | ×1 | ×1 |  | `src/contract.ts:65` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×1 | ×1 |  | `src/contract.ts:85-99` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×1 | ×2 |  | `src/contract.ts:118-126` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×3 |  | `src/contract.ts:12` |
| [`UserContent`](#interface-UserContent) | type | ×1 | ×1 |  | `src/contract.ts:102` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `src/contract.ts:129` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `src/contract.ts:13` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `src/contract.ts:128` |
| [`Cursor`](#interface-Cursor) | type | ×0 | ×0 |  | `src/contract.ts:15` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 |  | `src/contract.ts:139-146` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `src/contract.ts:21-28` |
| [`FileDiff`](#interface-FileDiff) | type | ×0 | ×0 |  | `src/contract.ts:130-136` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/contract.ts:14` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `src/contract.ts:117` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `src/contract.ts:64` |
| [`Page`](#interface-Page) | type | ×0 | ×0 |  | `src/contract.ts:19` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `src/contract.ts:100` |
| [`SecretRequest`](#interface-SecretRequest) | type | ×0 | ×0 |  | `src/contract.ts:137` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/contract.ts:112-115` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `src/contract.ts:105-111` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×0 | ×0 |  | `src/contract.ts:66` |

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/contract.ts:9` · type · ×3 files · ×5 uses

```ts
export type HarnessId
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `src/contract.ts:68` · type · ×2 files · ×5 uses

```ts
export type BuiltinTool
```

<a id="interface-Json"></a>

**`Json`** · `src/contract.ts:17` · type · ×2 files · ×2 uses

```ts
export type Json
```

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `src/contract.ts:18` · type · ×2 files · ×4 uses

```ts
export type JsonSchema
```

<a id="interface-McpServer"></a>

**`McpServer`** · `src/contract.ts:69-72` · type · ×2 files · ×4 uses

```ts
export type McpServer
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/contract.ts:10` · type · ×2 files · ×3 uses

```ts
export type ModelId
```

<a id="interface-SessionId"></a>

**`SessionId`** · `src/contract.ts:11` · type · ×2 files · ×3 uses

```ts
export type SessionId
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/contract.ts:62` · type · ×2 files · ×4 uses

```ts
export type ThinkingLevel
```

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `src/contract.ts:73-83` · type · ×1 files · ×1 uses

```ts
export type AgentDefinition
```

<a id="interface-Capability"></a>

**`Capability`** · `src/contract.ts:30-47` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-ContextBlock"></a>

**`ContextBlock`** · `src/contract.ts:103` · type · ×1 files · ×1 uses

```ts
export type ContextBlock
```

<a id="interface-Engine"></a>

**`Engine`** · `src/contract.ts:148-194` · interface · ×1 files · ×4 uses

```ts
export interface Engine
```

<a id="interface-EngineError"></a>

**`EngineError`** · `src/contract.ts:50-60` · class · ×1 files · ×2 uses

```ts
export class EngineError extends Error
```

The only error an engine operation rejects with; `capability` is set for `unsupported`.

<a id="interface-Harness"></a>

**`Harness`** · `src/contract.ts:65` · type · ×1 files · ×1 uses

```ts
export type Harness
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/contract.ts:85-99` · type · ×1 files · ×1 uses

```ts
export type SessionSummary
```

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/contract.ts:118-126` · type · ×1 files · ×2 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/contract.ts:12` · type · ×1 files · ×3 uses

```ts
export type TurnId
```

<a id="interface-UserContent"></a>

**`UserContent`** · `src/contract.ts:102` · type · ×1 files · ×1 uses

```ts
export type UserContent
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/contract.ts:129` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/contract.ts:13` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/contract.ts:128` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/contract.ts:15` · type · ×0 files · ×0 uses

```ts
export type Cursor
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/contract.ts:139-146` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `src/contract.ts:21-28` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-FileDiff"></a>

**`FileDiff`** · `src/contract.ts:130-136` · type · ×0 files · ×0 uses

```ts
export type FileDiff
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/contract.ts:14` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/contract.ts:117` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-Model"></a>

**`Model`** · `src/contract.ts:64` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-Page"></a>

**`Page`** · `src/contract.ts:19` · type · ×0 files · ×0 uses

```ts
export type Page<T>
```

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `src/contract.ts:100` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/contract.ts:137` · type · ×0 files · ×0 uses

```ts
export type SecretRequest
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/contract.ts:112-115` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/contract.ts:105-111` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/contract.ts:66` · type · ×0 files · ×0 uses

```ts
export type UsageMeter
```
