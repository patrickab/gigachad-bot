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
| [`SessionId`](#interface-SessionId) | type | ×6 | ×27 |  | `src/contract.ts:14` |
| [`Json`](#interface-Json) | type | ×5 | ×10 |  | `src/contract.ts:20` |
| [`EngineError`](#interface-EngineError) | class | ×3 | ×13 | The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation the… | `src/contract.ts:146-161` |
| [`HarnessId`](#interface-HarnessId) | type | ×3 | ×6 |  | `src/contract.ts:12` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×3 | ×5 |  | `src/contract.ts:21` |
| [`McpServer`](#interface-McpServer) | type | ×3 | ×5 |  | `src/contract.ts:181-184` |
| [`Notice`](#interface-Notice) | type | ×3 | ×5 |  | `src/contract.ts:247` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×2 | ×5 | `browser`: the engine's own browser for the session's agent, watched through `Engine.browser`. | `src/contract.ts:170-180` |
| [`Engine`](#interface-Engine) | interface | ×2 | ×5 |  | `src/contract.ts:381-455` |
| [`ModelId`](#interface-ModelId) | type | ×2 | ×3 |  | `src/contract.ts:13` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×2 | ×3 |  | `src/contract.ts:202-218` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×2 | ×4 |  | `src/contract.ts:163` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×1 | ×1 |  | `src/contract.ts:185-200` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `src/contract.ts:33-60` |
| [`ContextBlock`](#interface-ContextBlock) | type | ×1 | ×1 |  | `src/contract.ts:222` |
| [`Harness`](#interface-Harness) | type | ×1 | ×1 |  | `src/contract.ts:166` |
| [`StatusLine`](#interface-StatusLine) | type | ×1 | ×1 | `text: null`: the line with this `key` (per origin) is cleared. | `src/contract.ts:240` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×1 | ×2 |  | `src/contract.ts:311-332` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×3 |  | `src/contract.ts:15` |
| [`UserContent`](#interface-UserContent) | type | ×1 | ×1 |  | `src/contract.ts:221` |
| [`agentDirEntryIssue`](#interface-agentDirEntryIssue) | function | ×1 | ×1 | Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid. | `src/contract.ts:114-119` |
| [`agentDirFileIssue`](#interface-agentDirFileIssue) | function | ×1 | ×1 | Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid. | `src/contract.ts:122-128` |
| [`overlappingAgentDirEntry`](#interface-overlappingAgentDirEntry) | function | ×1 | ×1 | The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does. | `src/contract.ts:131-140` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `src/contract.ts:335` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `src/contract.ts:16` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×0 | ×0 | Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present… | `src/contract.ts:259-290` |
| [`ContextFold`](#interface-ContextFold) | type | ×0 | ×0 | One fold: `from` / `to` are transcript item ids, an inclusive range. | `src/contract.ts:293-308` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `src/contract.ts:334` |
| [`Cursor`](#interface-Cursor) | type | ×0 | ×0 |  | `src/contract.ts:18` |
| [`DialogAnswer`](#interface-DialogAnswer) | type | ×0 | ×0 | `value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer. | `src/contract.ts:365` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×0 | ×0 |  | `src/contract.ts:352-363` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 |  | `src/contract.ts:367-379` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `src/contract.ts:24-31` |
| [`FileDiff`](#interface-FileDiff) | type | ×0 | ×0 |  | `src/contract.ts:336-342` |
| [`HarnessCommand`](#interface-HarnessCommand) | type | ×0 | ×0 |  | `src/contract.ts:345-350` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/contract.ts:17` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `src/contract.ts:310` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `src/contract.ts:237` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `src/contract.ts:165` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | type | ×0 | ×0 | One named row inside a part (a tool, a skill). | `src/contract.ts:254` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×0 | ×0 |  | `src/contract.ts:242-246` |
| [`Page`](#interface-Page) | type | ×0 | ×0 |  | `src/contract.ts:22` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×0 | ×0 | A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up. | `src/contract.ts:250` |
| [`PiExtras`](#interface-PiExtras) | type | ×0 | ×0 | The `extras` value a Pi harness (`pi-bare`) reads. | `src/contract.ts:70-88` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `src/contract.ts:219` |
| [`SecretRequest`](#interface-SecretRequest) | type | ×0 | ×0 |  | `src/contract.ts:343` |
| [`TokenCount`](#interface-TokenCount) | type | ×0 | ×0 |  | `src/contract.ts:252` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/contract.ts:231-234` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `src/contract.ts:224-230` |
| [`UnappliedDefinitionField`](#interface-UnappliedDefinitionField) | type | ×0 | ×0 | A top-level field of an agent definition that a harness cannot apply. | `src/contract.ts:63-67` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×0 | ×0 |  | `src/contract.ts:167` |

<a id="interface-SessionId"></a>

**`SessionId`** · `src/contract.ts:14` · type · ×6 files · ×27 uses

```ts
export type SessionId
```

<a id="interface-Json"></a>

**`Json`** · `src/contract.ts:20` · type · ×5 files · ×10 uses

```ts
export type Json
```

<a id="interface-EngineError"></a>

**`EngineError`** · `src/contract.ts:146-161` · class · ×3 files · ×13 uses

```ts
export class EngineError extends Error
```

The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation
the engine or harness lacks) or `field` and `harness` (a definition field that harness cannot apply).

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/contract.ts:12` · type · ×3 files · ×6 uses

```ts
export type HarnessId
```

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `src/contract.ts:21` · type · ×3 files · ×5 uses

```ts
export type JsonSchema
```

<a id="interface-McpServer"></a>

**`McpServer`** · `src/contract.ts:181-184` · type · ×3 files · ×5 uses

```ts
export type McpServer
```

<a id="interface-Notice"></a>

**`Notice`** · `src/contract.ts:247` · type · ×3 files · ×5 uses

```ts
export type Notice
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `src/contract.ts:170-180` · type · ×2 files · ×5 uses

```ts
export type BuiltinTool
```

`browser`: the engine's own browser for the session's agent, watched through `Engine.browser`.

<a id="interface-Engine"></a>

**`Engine`** · `src/contract.ts:381-455` · interface · ×2 files · ×5 uses

```ts
export interface Engine
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/contract.ts:13` · type · ×2 files · ×3 uses

```ts
export type ModelId
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/contract.ts:202-218` · type · ×2 files · ×3 uses

```ts
export type SessionSummary
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/contract.ts:163` · type · ×2 files · ×4 uses

```ts
export type ThinkingLevel
```

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `src/contract.ts:185-200` · type · ×1 files · ×1 uses

```ts
export type AgentDefinition
```

<a id="interface-Capability"></a>

**`Capability`** · `src/contract.ts:33-60` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-ContextBlock"></a>

**`ContextBlock`** · `src/contract.ts:222` · type · ×1 files · ×1 uses

```ts
export type ContextBlock
```

<a id="interface-Harness"></a>

**`Harness`** · `src/contract.ts:166` · type · ×1 files · ×1 uses

```ts
export type Harness
```

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/contract.ts:240` · type · ×1 files · ×1 uses

```ts
export type StatusLine
```

`text: null`: the line with this `key` (per origin) is cleared.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/contract.ts:311-332` · type · ×1 files · ×2 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/contract.ts:15` · type · ×1 files · ×3 uses

```ts
export type TurnId
```

<a id="interface-UserContent"></a>

**`UserContent`** · `src/contract.ts:221` · type · ×1 files · ×1 uses

```ts
export type UserContent
```

<a id="interface-agentDirEntryIssue"></a>

**`agentDirEntryIssue`** · `src/contract.ts:114-119` · function · ×1 files · ×1 uses

```ts
export function agentDirEntryIssue(entry: string): string | null
```

Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid.

<a id="interface-agentDirFileIssue"></a>

**`agentDirFileIssue`** · `src/contract.ts:122-128` · function · ×1 files · ×1 uses

```ts
export function agentDirFileIssue(path: string): string | null
```

Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid.

<a id="interface-overlappingAgentDirEntry"></a>

**`overlappingAgentDirEntry`** · `src/contract.ts:131-140` · function · ×1 files · ×1 uses

```ts
export function overlappingAgentDirEntry(path: string, entries: string[]): string | null
```

The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/contract.ts:335` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/contract.ts:16` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/contract.ts:259-290` · type · ×0 files · ×0 uses

```ts
export type ContextBreakdown
```

Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present
wherever the engine has the data, for every harness alike. Rows of a part sum to at most that part's `tokens`.

<a id="interface-ContextFold"></a>

**`ContextFold`** · `src/contract.ts:293-308` · type · ×0 files · ×0 uses

```ts
export type ContextFold
```

One fold: `from` / `to` are transcript item ids, an inclusive range.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/contract.ts:334` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/contract.ts:18` · type · ×0 files · ×0 uses

```ts
export type Cursor
```

<a id="interface-DialogAnswer"></a>

**`DialogAnswer`** · `src/contract.ts:365` · type · ×0 files · ×0 uses

```ts
export type DialogAnswer
```

`value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/contract.ts:352-363` · type · ×0 files · ×0 uses

```ts
export type DialogRequest
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/contract.ts:367-379` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `src/contract.ts:24-31` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-FileDiff"></a>

**`FileDiff`** · `src/contract.ts:336-342` · type · ×0 files · ×0 uses

```ts
export type FileDiff
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/contract.ts:345-350` · type · ×0 files · ×0 uses

```ts
export type HarnessCommand
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/contract.ts:17` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/contract.ts:310` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `src/contract.ts:237` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-Model"></a>

**`Model`** · `src/contract.ts:165` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/contract.ts:254` · type · ×0 files · ×0 uses

```ts
export type NamedTokenCount
```

One named row inside a part (a tool, a skill).

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/contract.ts:242-246` · type · ×0 files · ×0 uses

```ts
export type NoticeAction
```

<a id="interface-Page"></a>

**`Page`** · `src/contract.ts:22` · type · ×0 files · ×0 uses

```ts
export type Page<T>
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/contract.ts:250` · type · ×0 files · ×0 uses

```ts
export type PendingMessage
```

A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up.

<a id="interface-PiExtras"></a>

**`PiExtras`** · `src/contract.ts:70-88` · type · ×0 files · ×0 uses

```ts
export type PiExtras
```

The `extras` value a Pi harness (`pi-bare`) reads.

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `src/contract.ts:219` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/contract.ts:343` · type · ×0 files · ×0 uses

```ts
export type SecretRequest
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/contract.ts:252` · type · ×0 files · ×0 uses

```ts
export type TokenCount
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/contract.ts:231-234` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/contract.ts:224-230` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UnappliedDefinitionField"></a>

**`UnappliedDefinitionField`** · `src/contract.ts:63-67` · type · ×0 files · ×0 uses

```ts
export type UnappliedDefinitionField
```

A top-level field of an agent definition that a harness cannot apply.

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/contract.ts:167` · type · ×0 files · ×0 uses

```ts
export type UsageMeter
```
