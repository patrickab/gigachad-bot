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
| [`EngineError`](#interface-EngineError) | class | ×3 | ×13 | The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation the… | `src/contract.ts:148-163` |
| [`HarnessId`](#interface-HarnessId) | type | ×3 | ×6 |  | `src/contract.ts:12` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×3 | ×5 |  | `src/contract.ts:21` |
| [`McpServer`](#interface-McpServer) | type | ×3 | ×5 |  | `src/contract.ts:183-186` |
| [`Notice`](#interface-Notice) | type | ×3 | ×5 |  | `src/contract.ts:249` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×2 | ×5 | `browser`: the engine's own browser for the session's agent, watched through `Engine.browser`. | `src/contract.ts:172-182` |
| [`Engine`](#interface-Engine) | interface | ×2 | ×5 |  | `src/contract.ts:442-524` |
| [`ModelId`](#interface-ModelId) | type | ×2 | ×3 |  | `src/contract.ts:13` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×2 | ×3 |  | `src/contract.ts:204-220` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×2 | ×4 |  | `src/contract.ts:165` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×1 | ×1 |  | `src/contract.ts:187-202` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `src/contract.ts:33-62` |
| [`ContextBlock`](#interface-ContextBlock) | type | ×1 | ×1 |  | `src/contract.ts:224` |
| [`Harness`](#interface-Harness) | type | ×1 | ×1 |  | `src/contract.ts:168` |
| [`RunHooks`](#interface-RunHooks) | type | ×1 | ×1 | Callbacks a client registers for a session on its Engine connection (`createSession`'s `hooks`, `attachHooks`). | `src/contract.ts:432-440` |
| [`StatusLine`](#interface-StatusLine) | type | ×1 | ×1 | `text: null`: the line with this `key` (per origin) is cleared. | `src/contract.ts:242` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×1 | ×2 |  | `src/contract.ts:313-334` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×3 |  | `src/contract.ts:15` |
| [`UserContent`](#interface-UserContent) | type | ×1 | ×1 |  | `src/contract.ts:223` |
| [`agentDirEntryIssue`](#interface-agentDirEntryIssue) | function | ×1 | ×1 | Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid. | `src/contract.ts:116-121` |
| [`agentDirFileIssue`](#interface-agentDirFileIssue) | function | ×1 | ×1 | Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid. | `src/contract.ts:124-130` |
| [`overlappingAgentDirEntry`](#interface-overlappingAgentDirEntry) | function | ×1 | ×1 | The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does. | `src/contract.ts:133-142` |
| [`Awaitable`](#interface-Awaitable) | type | ×0 | ×0 |  | `src/contract.ts:423` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `src/contract.ts:337` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `src/contract.ts:16` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×0 | ×0 | Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present… | `src/contract.ts:261-292` |
| [`ContextFold`](#interface-ContextFold) | type | ×0 | ×0 | One fold: `from` / `to` are transcript item ids, an inclusive range. | `src/contract.ts:295-310` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `src/contract.ts:336` |
| [`Cursor`](#interface-Cursor) | type | ×0 | ×0 |  | `src/contract.ts:18` |
| [`DialogAnswer`](#interface-DialogAnswer) | type | ×0 | ×0 | `value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer. | `src/contract.ts:367` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×0 | ×0 |  | `src/contract.ts:354-365` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 |  | `src/contract.ts:369-381` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `src/contract.ts:24-31` |
| [`FileDiff`](#interface-FileDiff) | type | ×0 | ×0 |  | `src/contract.ts:338-344` |
| [`HarnessCommand`](#interface-HarnessCommand) | type | ×0 | ×0 |  | `src/contract.ts:347-352` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/contract.ts:17` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `src/contract.ts:312` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `src/contract.ts:239` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `src/contract.ts:167` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | type | ×0 | ×0 | One named row inside a part (a tool, a skill). | `src/contract.ts:256` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×0 | ×0 |  | `src/contract.ts:244-248` |
| [`Page`](#interface-Page) | type | ×0 | ×0 |  | `src/contract.ts:22` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×0 | ×0 | A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up. | `src/contract.ts:252` |
| [`PiExtras`](#interface-PiExtras) | type | ×0 | ×0 | The `extras` value a Pi harness (`pi-bare`) reads. | `src/contract.ts:72-90` |
| [`RunEnd`](#interface-RunEnd) | type | ×0 | ×0 |  | `src/contract.ts:401-408` |
| [`RunEndDecision`](#interface-RunEndDecision) | type | ×0 | ×0 |  | `src/contract.ts:409` |
| [`RunUsage`](#interface-RunUsage) | type | ×0 | ×0 |  | `src/contract.ts:411-420` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `src/contract.ts:221` |
| [`SecretRequest`](#interface-SecretRequest) | type | ×0 | ×0 |  | `src/contract.ts:345` |
| [`TokenCount`](#interface-TokenCount) | type | ×0 | ×0 |  | `src/contract.ts:254` |
| [`ToolCallRequest`](#interface-ToolCallRequest) | type | ×0 | ×0 | A tool call of a gated session, put to `RunHooks.beforeTool` before it runs. | `src/contract.ts:384-398` |
| [`ToolDecision`](#interface-ToolDecision) | type | ×0 | ×0 |  | `src/contract.ts:399` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/contract.ts:233-236` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `src/contract.ts:226-232` |
| [`UnappliedDefinitionField`](#interface-UnappliedDefinitionField) | type | ×0 | ×0 | A top-level field of an agent definition that a harness cannot apply. | `src/contract.ts:65-69` |
| [`UsageDecision`](#interface-UsageDecision) | type | ×0 | ×0 |  | `src/contract.ts:421` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×0 | ×0 |  | `src/contract.ts:169` |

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

**`EngineError`** · `src/contract.ts:148-163` · class · ×3 files · ×13 uses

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

**`McpServer`** · `src/contract.ts:183-186` · type · ×3 files · ×5 uses

```ts
export type McpServer
```

<a id="interface-Notice"></a>

**`Notice`** · `src/contract.ts:249` · type · ×3 files · ×5 uses

```ts
export type Notice
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `src/contract.ts:172-182` · type · ×2 files · ×5 uses

```ts
export type BuiltinTool
```

`browser`: the engine's own browser for the session's agent, watched through `Engine.browser`.

<a id="interface-Engine"></a>

**`Engine`** · `src/contract.ts:442-524` · interface · ×2 files · ×5 uses

```ts
export interface Engine
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/contract.ts:13` · type · ×2 files · ×3 uses

```ts
export type ModelId
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/contract.ts:204-220` · type · ×2 files · ×3 uses

```ts
export type SessionSummary
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/contract.ts:165` · type · ×2 files · ×4 uses

```ts
export type ThinkingLevel
```

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `src/contract.ts:187-202` · type · ×1 files · ×1 uses

```ts
export type AgentDefinition
```

<a id="interface-Capability"></a>

**`Capability`** · `src/contract.ts:33-62` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-ContextBlock"></a>

**`ContextBlock`** · `src/contract.ts:224` · type · ×1 files · ×1 uses

```ts
export type ContextBlock
```

<a id="interface-Harness"></a>

**`Harness`** · `src/contract.ts:168` · type · ×1 files · ×1 uses

```ts
export type Harness
```

<a id="interface-RunHooks"></a>

**`RunHooks`** · `src/contract.ts:432-440` · type · ×1 files · ×1 uses

```ts
export type RunHooks
```

Callbacks a client registers for a session on its Engine connection (`createSession`'s `hooks`, `attachHooks`).
- `beforeTool` (capability `toolHooks`): decides every gated tool call before it runs; a throwing `decide` denies
- `onRunEnd`: once per run end, after `turn.ended`; `continue` sends `message` as the next run, `stop` drops unread
  steer and queued messages; a throwing callback counts as `done`
- `onUsage`: after each usage update of an active run, never overlapping per session, coalesced to the latest;
  `stop` interrupts the run; a throwing callback counts as `continue`

<a id="interface-StatusLine"></a>

**`StatusLine`** · `src/contract.ts:242` · type · ×1 files · ×1 uses

```ts
export type StatusLine
```

`text: null`: the line with this `key` (per origin) is cleared.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/contract.ts:313-334` · type · ×1 files · ×2 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/contract.ts:15` · type · ×1 files · ×3 uses

```ts
export type TurnId
```

<a id="interface-UserContent"></a>

**`UserContent`** · `src/contract.ts:223` · type · ×1 files · ×1 uses

```ts
export type UserContent
```

<a id="interface-agentDirEntryIssue"></a>

**`agentDirEntryIssue`** · `src/contract.ts:116-121` · function · ×1 files · ×1 uses

```ts
export function agentDirEntryIssue(entry: string): string | null
```

Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid.

<a id="interface-agentDirFileIssue"></a>

**`agentDirFileIssue`** · `src/contract.ts:124-130` · function · ×1 files · ×1 uses

```ts
export function agentDirFileIssue(path: string): string | null
```

Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid.

<a id="interface-overlappingAgentDirEntry"></a>

**`overlappingAgentDirEntry`** · `src/contract.ts:133-142` · function · ×1 files · ×1 uses

```ts
export function overlappingAgentDirEntry(path: string, entries: string[]): string | null
```

The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does.

<a id="interface-Awaitable"></a>

**`Awaitable`** · `src/contract.ts:423` · type · ×0 files · ×0 uses

```ts
export type Awaitable<T>
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/contract.ts:337` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/contract.ts:16` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/contract.ts:261-292` · type · ×0 files · ×0 uses

```ts
export type ContextBreakdown
```

Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present
wherever the engine has the data, for every harness alike. Rows of a part sum to at most that part's `tokens`.

<a id="interface-ContextFold"></a>

**`ContextFold`** · `src/contract.ts:295-310` · type · ×0 files · ×0 uses

```ts
export type ContextFold
```

One fold: `from` / `to` are transcript item ids, an inclusive range.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/contract.ts:336` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/contract.ts:18` · type · ×0 files · ×0 uses

```ts
export type Cursor
```

<a id="interface-DialogAnswer"></a>

**`DialogAnswer`** · `src/contract.ts:367` · type · ×0 files · ×0 uses

```ts
export type DialogAnswer
```

`value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/contract.ts:354-365` · type · ×0 files · ×0 uses

```ts
export type DialogRequest
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/contract.ts:369-381` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `src/contract.ts:24-31` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-FileDiff"></a>

**`FileDiff`** · `src/contract.ts:338-344` · type · ×0 files · ×0 uses

```ts
export type FileDiff
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/contract.ts:347-352` · type · ×0 files · ×0 uses

```ts
export type HarnessCommand
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/contract.ts:17` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/contract.ts:312` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `src/contract.ts:239` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-Model"></a>

**`Model`** · `src/contract.ts:167` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/contract.ts:256` · type · ×0 files · ×0 uses

```ts
export type NamedTokenCount
```

One named row inside a part (a tool, a skill).

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/contract.ts:244-248` · type · ×0 files · ×0 uses

```ts
export type NoticeAction
```

<a id="interface-Page"></a>

**`Page`** · `src/contract.ts:22` · type · ×0 files · ×0 uses

```ts
export type Page<T>
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/contract.ts:252` · type · ×0 files · ×0 uses

```ts
export type PendingMessage
```

A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up.

<a id="interface-PiExtras"></a>

**`PiExtras`** · `src/contract.ts:72-90` · type · ×0 files · ×0 uses

```ts
export type PiExtras
```

The `extras` value a Pi harness (`pi-bare`) reads.

<a id="interface-RunEnd"></a>

**`RunEnd`** · `src/contract.ts:401-408` · type · ×0 files · ×0 uses

```ts
export type RunEnd
```

<a id="interface-RunEndDecision"></a>

**`RunEndDecision`** · `src/contract.ts:409` · type · ×0 files · ×0 uses

```ts
export type RunEndDecision
```

<a id="interface-RunUsage"></a>

**`RunUsage`** · `src/contract.ts:411-420` · type · ×0 files · ×0 uses

```ts
export type RunUsage
```

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `src/contract.ts:221` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/contract.ts:345` · type · ×0 files · ×0 uses

```ts
export type SecretRequest
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/contract.ts:254` · type · ×0 files · ×0 uses

```ts
export type TokenCount
```

<a id="interface-ToolCallRequest"></a>

**`ToolCallRequest`** · `src/contract.ts:384-398` · type · ×0 files · ×0 uses

```ts
export type ToolCallRequest
```

A tool call of a gated session, put to `RunHooks.beforeTool` before it runs.

<a id="interface-ToolDecision"></a>

**`ToolDecision`** · `src/contract.ts:399` · type · ×0 files · ×0 uses

```ts
export type ToolDecision
```

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/contract.ts:233-236` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/contract.ts:226-232` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UnappliedDefinitionField"></a>

**`UnappliedDefinitionField`** · `src/contract.ts:65-69` · type · ×0 files · ×0 uses

```ts
export type UnappliedDefinitionField
```

A top-level field of an agent definition that a harness cannot apply.

<a id="interface-UsageDecision"></a>

**`UsageDecision`** · `src/contract.ts:421` · type · ×0 files · ×0 uses

```ts
export type UsageDecision
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/contract.ts:169` · type · ×0 files · ×0 uses

```ts
export type UsageMeter
```
