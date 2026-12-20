# `src/contract.ts`

The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError. Provides:…

## Directory

- [`src/`](../src.md)

## Imported by

- [`src/index.ts`](index.ts.md)
- [`src/roles/loadRole.ts`](roles/loadRole.ts.md)
- [`src/roles/role.ts`](roles/role.ts.md)
- [`src/roles/runRole.ts`](roles/runRole.ts.md)
- [`src/tools/mcp.ts`](tools/mcp.ts.md)
- [`src/tools/sessionEvents.ts`](tools/sessionEvents.ts.md)
- [`src/tools/tokenStore.ts`](tools/tokenStore.ts.md)
- [`src/tools/toolServer.ts`](tools/toolServer.ts.md)
- [`src/tools/types.ts`](tools/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionId`](#interface-SessionId) | type | ×6 | ×19 |  | `src/contract.ts:11` |
| [`Json`](#interface-Json) | type | ×5 | ×7 |  | `src/contract.ts:17` |
| [`EngineError`](#interface-EngineError) | class | ×3 | ×12 | The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation the… | `src/contract.ts:64-79` |
| [`HarnessId`](#interface-HarnessId) | type | ×3 | ×5 |  | `src/contract.ts:9` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×3 | ×5 |  | `src/contract.ts:18` |
| [`McpServer`](#interface-McpServer) | type | ×3 | ×5 |  | `src/contract.ts:99-102` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×2 | ×5 | `browser`: the engine's own browser for the session's agent, watched through `Engine.browser`. | `src/contract.ts:88-98` |
| [`Engine`](#interface-Engine) | interface | ×2 | ×5 |  | `src/contract.ts:205-269` |
| [`ModelId`](#interface-ModelId) | type | ×2 | ×3 |  | `src/contract.ts:10` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×2 | ×3 |  | `src/contract.ts:115-131` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×2 | ×4 |  | `src/contract.ts:81` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×1 | ×1 |  | `src/contract.ts:103-113` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `src/contract.ts:30-51` |
| [`ContextBlock`](#interface-ContextBlock) | type | ×1 | ×1 |  | `src/contract.ts:135` |
| [`Harness`](#interface-Harness) | type | ×1 | ×1 |  | `src/contract.ts:84` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×1 | ×2 |  | `src/contract.ts:150-158` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×3 |  | `src/contract.ts:12` |
| [`UserContent`](#interface-UserContent) | type | ×1 | ×1 |  | `src/contract.ts:134` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `src/contract.ts:161` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `src/contract.ts:13` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `src/contract.ts:160` |
| [`Cursor`](#interface-Cursor) | type | ×0 | ×0 |  | `src/contract.ts:15` |
| [`DialogAnswer`](#interface-DialogAnswer) | type | ×0 | ×0 | `value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer. | `src/contract.ts:191` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×0 | ×0 |  | `src/contract.ts:178-189` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 |  | `src/contract.ts:193-203` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `src/contract.ts:21-28` |
| [`FileDiff`](#interface-FileDiff) | type | ×0 | ×0 |  | `src/contract.ts:162-168` |
| [`HarnessCommand`](#interface-HarnessCommand) | type | ×0 | ×0 |  | `src/contract.ts:171-176` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/contract.ts:14` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `src/contract.ts:149` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `src/contract.ts:83` |
| [`Page`](#interface-Page) | type | ×0 | ×0 |  | `src/contract.ts:19` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `src/contract.ts:132` |
| [`SecretRequest`](#interface-SecretRequest) | type | ×0 | ×0 |  | `src/contract.ts:169` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/contract.ts:144-147` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `src/contract.ts:137-143` |
| [`UnappliedDefinitionField`](#interface-UnappliedDefinitionField) | type | ×0 | ×0 | A top-level field of an agent definition that a harness cannot apply. | `src/contract.ts:54-58` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×0 | ×0 |  | `src/contract.ts:85` |

<a id="interface-SessionId"></a>

**`SessionId`** · `src/contract.ts:11` · type · ×6 files · ×19 uses

```ts
export type SessionId
```

<a id="interface-Json"></a>

**`Json`** · `src/contract.ts:17` · type · ×5 files · ×7 uses

```ts
export type Json
```

<a id="interface-EngineError"></a>

**`EngineError`** · `src/contract.ts:64-79` · class · ×3 files · ×12 uses

```ts
export class EngineError extends Error
```

The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation
the engine or harness lacks) or `field` and `harness` (a definition field that harness cannot apply).

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/contract.ts:9` · type · ×3 files · ×5 uses

```ts
export type HarnessId
```

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `src/contract.ts:18` · type · ×3 files · ×5 uses

```ts
export type JsonSchema
```

<a id="interface-McpServer"></a>

**`McpServer`** · `src/contract.ts:99-102` · type · ×3 files · ×5 uses

```ts
export type McpServer
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `src/contract.ts:88-98` · type · ×2 files · ×5 uses

```ts
export type BuiltinTool
```

`browser`: the engine's own browser for the session's agent, watched through `Engine.browser`.

<a id="interface-Engine"></a>

**`Engine`** · `src/contract.ts:205-269` · interface · ×2 files · ×5 uses

```ts
export interface Engine
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/contract.ts:10` · type · ×2 files · ×3 uses

```ts
export type ModelId
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/contract.ts:115-131` · type · ×2 files · ×3 uses

```ts
export type SessionSummary
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/contract.ts:81` · type · ×2 files · ×4 uses

```ts
export type ThinkingLevel
```

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `src/contract.ts:103-113` · type · ×1 files · ×1 uses

```ts
export type AgentDefinition
```

<a id="interface-Capability"></a>

**`Capability`** · `src/contract.ts:30-51` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-ContextBlock"></a>

**`ContextBlock`** · `src/contract.ts:135` · type · ×1 files · ×1 uses

```ts
export type ContextBlock
```

<a id="interface-Harness"></a>

**`Harness`** · `src/contract.ts:84` · type · ×1 files · ×1 uses

```ts
export type Harness
```

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/contract.ts:150-158` · type · ×1 files · ×2 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/contract.ts:12` · type · ×1 files · ×3 uses

```ts
export type TurnId
```

<a id="interface-UserContent"></a>

**`UserContent`** · `src/contract.ts:134` · type · ×1 files · ×1 uses

```ts
export type UserContent
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/contract.ts:161` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/contract.ts:13` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/contract.ts:160` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/contract.ts:15` · type · ×0 files · ×0 uses

```ts
export type Cursor
```

<a id="interface-DialogAnswer"></a>

**`DialogAnswer`** · `src/contract.ts:191` · type · ×0 files · ×0 uses

```ts
export type DialogAnswer
```

`value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/contract.ts:178-189` · type · ×0 files · ×0 uses

```ts
export type DialogRequest
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/contract.ts:193-203` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `src/contract.ts:21-28` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-FileDiff"></a>

**`FileDiff`** · `src/contract.ts:162-168` · type · ×0 files · ×0 uses

```ts
export type FileDiff
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/contract.ts:171-176` · type · ×0 files · ×0 uses

```ts
export type HarnessCommand
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/contract.ts:14` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/contract.ts:149` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-Model"></a>

**`Model`** · `src/contract.ts:83` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-Page"></a>

**`Page`** · `src/contract.ts:19` · type · ×0 files · ×0 uses

```ts
export type Page<T>
```

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `src/contract.ts:132` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/contract.ts:169` · type · ×0 files · ×0 uses

```ts
export type SecretRequest
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/contract.ts:144-147` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/contract.ts:137-143` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UnappliedDefinitionField"></a>

**`UnappliedDefinitionField`** · `src/contract.ts:54-58` · type · ×0 files · ×0 uses

```ts
export type UnappliedDefinitionField
```

A top-level field of an agent definition that a harness cannot apply.

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/contract.ts:85` · type · ×0 files · ×0 uses

```ts
export type UsageMeter
```
