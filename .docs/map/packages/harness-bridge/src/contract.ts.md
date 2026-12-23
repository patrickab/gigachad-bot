# `packages/harness-bridge/src/contract.ts`

The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError.

Holds Capability, Engine, transcript items, events, run hooks and the pure agent dir validators. Ids are branded strings.

Provides:
- Engine interface and all its data types
- Capability union
- EngineError
- agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry

Invariants:
- Nothing engine-specific appears here
- Names only what the Pi engine provides; the one Capability Pi does not declare is fileRestore (rewind/removeTurn restoreFiles)

Facts:
- TranscriptItem keeps the `subagent` shape and BuiltinTool keeps `browser`: stored frozen transcripts and agent definitions use them
- No Engine member for session import/resync, diffs, the engine browser or secrets, and send takes no context blocks; context reaches an agent through injectContext

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](pi/catalogue.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](pi/marks.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](places/layer.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](places/merge.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](places/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](roles/role.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](roles/runRole.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](tools/mcp.ts.md)
- [`packages/harness-bridge/src/tools/sessionEvents.ts`](tools/sessionEvents.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tools/tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](tools/toolServer.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](tools/types.ts.md)
- [`packages/harness-bridge/src/values.ts`](values.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Json`](#interface-Json) | type | ×9 | ×21 |  | `packages/harness-bridge/src/contract.ts:20` |
| [`SessionId`](#interface-SessionId) | type | ×8 | ×40 |  | `packages/harness-bridge/src/contract.ts:14` |
| [`HarnessId`](#interface-HarnessId) | type | ×6 | ×10 |  | `packages/harness-bridge/src/contract.ts:12` |
| [`McpServer`](#interface-McpServer) | type | ×6 | ×8 |  | `packages/harness-bridge/src/contract.ts:193-196` |
| [`ModelId`](#interface-ModelId) | type | ×6 | ×9 |  | `packages/harness-bridge/src/contract.ts:13` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×6 | ×11 |  | `packages/harness-bridge/src/contract.ts:175` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×5 | ×8 | `browser`: a browser the engine itself gives the session's agent, not a tool of the harness. | `packages/harness-bridge/src/contract.ts:182-192` |
| [`EngineError`](#interface-EngineError) | class | ×5 | ×19 | The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation the… | `packages/harness-bridge/src/contract.ts:157-173` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×3 | ×3 |  | `packages/harness-bridge/src/contract.ts:197-212` |
| [`Engine`](#interface-Engine) | interface | ×3 | ×6 | - Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another | `packages/harness-bridge/src/contract.ts:508-623` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×3 | ×7 |  | `packages/harness-bridge/src/contract.ts:21` |
| [`Notice`](#interface-Notice) | type | ×3 | ×5 |  | `packages/harness-bridge/src/contract.ts:266` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×2 | ×3 |  | `packages/harness-bridge/src/contract.ts:214-238` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:33-62` |
| [`Cursor`](#interface-Cursor) | type | ×1 | ×3 |  | `packages/harness-bridge/src/contract.ts:18` |
| [`Harness`](#interface-Harness) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:178` |
| [`InjectionSource`](#interface-InjectionSource) | type | ×1 | ×1 | Who injected a context: a background process the consumer runs, a tool of a tool server, or the consumer itself. | `packages/harness-bridge/src/contract.ts:272-275` |
| [`Page`](#interface-Page) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:22` |
| [`RunHooks`](#interface-RunHooks) | type | ×1 | ×1 | Callbacks a client registers for a session on its Engine connection (`createSession`'s `hooks`, `attachHooks`). | `packages/harness-bridge/src/contract.ts:493-501` |
| [`StatusLine`](#interface-StatusLine) | type | ×1 | ×1 | `text: null`: the line with this `key` (per origin) is cleared. | `packages/harness-bridge/src/contract.ts:259` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×1 | ×2 |  | `packages/harness-bridge/src/contract.ts:363-393` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×3 |  | `packages/harness-bridge/src/contract.ts:15` |
| [`UserContent`](#interface-UserContent) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:241` |
| [`agentDirEntryIssue`](#interface-agentDirEntryIssue) | function | ×1 | ×1 | Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid. | `packages/harness-bridge/src/contract.ts:118-123` |
| [`agentDirFileIssue`](#interface-agentDirFileIssue) | function | ×1 | ×1 | Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid. | `packages/harness-bridge/src/contract.ts:126-132` |
| [`overlappingAgentDirEntry`](#interface-overlappingAgentDirEntry) | function | ×1 | ×1 | The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does. | `packages/harness-bridge/src/contract.ts:135-144` |
| [`Awaitable`](#interface-Awaitable) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:484` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:396` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:16` |
| [`ConflictReason`](#interface-ConflictReason) | type | ×0 | ×0 | Why an operation refused with `conflict`, where the operation names one. `open_elsewhere`: the session has a writer… | `packages/harness-bridge/src/contract.ts:150` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×0 | ×0 | Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present… | `packages/harness-bridge/src/contract.ts:308-342` |
| [`ContextFold`](#interface-ContextFold) | type | ×0 | ×0 | One fold: `from` / `to` are transcript item ids, an inclusive range. | `packages/harness-bridge/src/contract.ts:345-360` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:395` |
| [`DialogAnswer`](#interface-DialogAnswer) | type | ×0 | ×0 | `value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer. | `packages/harness-bridge/src/contract.ts:422` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:409-420` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 | An item the harness streams (an assistant text) arrives as `item.added`, then as `item.updated` of the same id while it… | `packages/harness-bridge/src/contract.ts:428-439` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:24-31` |
| [`HarnessCommand`](#interface-HarnessCommand) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:398-407` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:17` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:362` |
| [`InjectResult`](#interface-InjectResult) | type | ×0 | ×0 | Where an injection went. | `packages/harness-bridge/src/contract.ts:293-299` |
| [`InjectedContext`](#interface-InjectedContext) | type | ×0 | ×0 | A text for the session's agent that did not come from the user, with a one-line summary for the user. | `packages/harness-bridge/src/contract.ts:281-290` |
| [`InjectionOutcome`](#interface-InjectionOutcome) | type | ×0 | ×0 | How the user should read the injection's summary. | `packages/harness-bridge/src/contract.ts:278` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `packages/harness-bridge/src/contract.ts:256` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:177` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | type | ×0 | ×0 | One named row inside a part (a tool, a skill). | `packages/harness-bridge/src/contract.ts:303` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:261-265` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×0 | ×0 | A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up. | `packages/harness-bridge/src/contract.ts:269` |
| [`PiExtras`](#interface-PiExtras) | type | ×0 | ×0 | The `extras` value a Pi harness (`pi-bare`) reads. | `packages/harness-bridge/src/contract.ts:72-92` |
| [`RunEnd`](#interface-RunEnd) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:462-469` |
| [`RunEndDecision`](#interface-RunEndDecision) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:470` |
| [`RunUsage`](#interface-RunUsage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:472-481` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:239` |
| [`TokenCount`](#interface-TokenCount) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:301` |
| [`ToolCallRequest`](#interface-ToolCallRequest) | type | ×0 | ×0 | A tool call of a gated session, put to `RunHooks.beforeTool` before it runs. | `packages/harness-bridge/src/contract.ts:442-458` |
| [`ToolDecision`](#interface-ToolDecision) | type | ×0 | ×0 | A denied call does not run: its `tool_result` is an error whose output holds `reason`. | `packages/harness-bridge/src/contract.ts:460` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:250-253` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:243-249` |
| [`UnappliedDefinitionField`](#interface-UnappliedDefinitionField) | type | ×0 | ×0 | A top-level field of an agent definition that a harness cannot apply. | `packages/harness-bridge/src/contract.ts:65-69` |
| [`UsageDecision`](#interface-UsageDecision) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:482` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:179` |

<a id="interface-Json"></a>

**`Json`** · `packages/harness-bridge/src/contract.ts:20` · type · ×9 files · ×21 uses

```ts
export type Json
```

<a id="interface-SessionId"></a>

**`SessionId`** · `packages/harness-bridge/src/contract.ts:14` · type · ×8 files · ×40 uses

```ts
export type SessionId
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `packages/harness-bridge/src/contract.ts:12` · type · ×6 files · ×10 uses

```ts
export type HarnessId
```

<a id="interface-McpServer"></a>

**`McpServer`** · `packages/harness-bridge/src/contract.ts:193-196` · type · ×6 files · ×8 uses

```ts
export type McpServer
```

<a id="interface-ModelId"></a>

**`ModelId`** · `packages/harness-bridge/src/contract.ts:13` · type · ×6 files · ×9 uses

```ts
export type ModelId
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/harness-bridge/src/contract.ts:175` · type · ×6 files · ×11 uses

```ts
export type ThinkingLevel
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `packages/harness-bridge/src/contract.ts:182-192` · type · ×5 files · ×8 uses

```ts
export type BuiltinTool
```

`browser`: a browser the engine itself gives the session's agent, not a tool of the harness.

<a id="interface-EngineError"></a>

**`EngineError`** · `packages/harness-bridge/src/contract.ts:157-173` · class · ×5 files · ×19 uses

```ts
export class EngineError extends Error
```

The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation
the engine or harness lacks) or `field` and `harness` (a definition field that harness cannot apply). A `conflict`
one may carry `conflict`, where the operation names a reason.

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `packages/harness-bridge/src/contract.ts:197-212` · type · ×3 files · ×3 uses

```ts
export type AgentDefinition
```

<a id="interface-Engine"></a>

**`Engine`** · `packages/harness-bridge/src/contract.ts:508-623` · interface · ×3 files · ×6 uses

```ts
export interface Engine
```

- Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another
- An operation gated by a capability the session's harness lacks rejects `unsupported` with that capability before
  any other validation

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `packages/harness-bridge/src/contract.ts:21` · type · ×3 files · ×7 uses

```ts
export type JsonSchema
```

<a id="interface-Notice"></a>

**`Notice`** · `packages/harness-bridge/src/contract.ts:266` · type · ×3 files · ×5 uses

```ts
export type Notice
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `packages/harness-bridge/src/contract.ts:214-238` · type · ×2 files · ×3 uses

```ts
export type SessionSummary
```

<a id="interface-Capability"></a>

**`Capability`** · `packages/harness-bridge/src/contract.ts:33-62` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-Cursor"></a>

**`Cursor`** · `packages/harness-bridge/src/contract.ts:18` · type · ×1 files · ×3 uses

```ts
export type Cursor
```

<a id="interface-Harness"></a>

**`Harness`** · `packages/harness-bridge/src/contract.ts:178` · type · ×1 files · ×1 uses

```ts
export type Harness
```

<a id="interface-InjectionSource"></a>

**`InjectionSource`** · `packages/harness-bridge/src/contract.ts:272-275` · type · ×1 files · ×1 uses

```ts
export type InjectionSource
```

Who injected a context: a background process the consumer runs, a tool of a tool server, or the consumer itself.

<a id="interface-Page"></a>

**`Page`** · `packages/harness-bridge/src/contract.ts:22` · type · ×1 files · ×1 uses

```ts
export type Page<T>
```

<a id="interface-RunHooks"></a>

**`RunHooks`** · `packages/harness-bridge/src/contract.ts:493-501` · type · ×1 files · ×1 uses

```ts
export type RunHooks
```

Callbacks a client registers for a session on its Engine connection (`createSession`'s `hooks`, `attachHooks`).
- `beforeTool` (capability `toolHooks`): decides every gated tool call before it runs; a throwing `decide` denies
- `onRunEnd`: once per run end, after `turn.ended`; `continue` sends `message` as the next run, `stop` drops unread
  steer and queued messages (a dropped queued turn awaits as `interrupted`); a throwing callback counts as `done`
- `onUsage`: after each usage update of an active run, never overlapping per session, coalesced to the latest;
  `stop` interrupts the run; a throwing callback counts as `continue`

<a id="interface-StatusLine"></a>

**`StatusLine`** · `packages/harness-bridge/src/contract.ts:259` · type · ×1 files · ×1 uses

```ts
export type StatusLine
```

`text: null`: the line with this `key` (per origin) is cleared.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `packages/harness-bridge/src/contract.ts:363-393` · type · ×1 files · ×2 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `packages/harness-bridge/src/contract.ts:15` · type · ×1 files · ×3 uses

```ts
export type TurnId
```

<a id="interface-UserContent"></a>

**`UserContent`** · `packages/harness-bridge/src/contract.ts:241` · type · ×1 files · ×1 uses

```ts
export type UserContent
```

<a id="interface-agentDirEntryIssue"></a>

**`agentDirEntryIssue`** · `packages/harness-bridge/src/contract.ts:118-123` · function · ×1 files · ×1 uses

```ts
export function agentDirEntryIssue(entry: string): string | null
```

Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid.

<a id="interface-agentDirFileIssue"></a>

**`agentDirFileIssue`** · `packages/harness-bridge/src/contract.ts:126-132` · function · ×1 files · ×1 uses

```ts
export function agentDirFileIssue(path: string): string | null
```

Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid.

<a id="interface-overlappingAgentDirEntry"></a>

**`overlappingAgentDirEntry`** · `packages/harness-bridge/src/contract.ts:135-144` · function · ×1 files · ×1 uses

```ts
export function overlappingAgentDirEntry(path: string, entries: string[]): string | null
```

The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does.

<a id="interface-Awaitable"></a>

**`Awaitable`** · `packages/harness-bridge/src/contract.ts:484` · type · ×0 files · ×0 uses

```ts
export type Awaitable<T>
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `packages/harness-bridge/src/contract.ts:396` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `packages/harness-bridge/src/contract.ts:16` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ConflictReason"></a>

**`ConflictReason`** · `packages/harness-bridge/src/contract.ts:150` · type · ×0 files · ×0 uses

```ts
export type ConflictReason
```

Why an operation refused with `conflict`, where the operation names one. `open_elsewhere`: the session has a writer
outside the engine.

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `packages/harness-bridge/src/contract.ts:308-342` · type · ×0 files · ×0 uses

```ts
export type ContextBreakdown
```

Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present
wherever the engine has the data, for every harness alike. Rows of a part sum to at most that part's `tokens`.

<a id="interface-ContextFold"></a>

**`ContextFold`** · `packages/harness-bridge/src/contract.ts:345-360` · type · ×0 files · ×0 uses

```ts
export type ContextFold
```

One fold: `from` / `to` are transcript item ids, an inclusive range.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `packages/harness-bridge/src/contract.ts:395` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-DialogAnswer"></a>

**`DialogAnswer`** · `packages/harness-bridge/src/contract.ts:422` · type · ×0 files · ×0 uses

```ts
export type DialogAnswer
```

`value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `packages/harness-bridge/src/contract.ts:409-420` · type · ×0 files · ×0 uses

```ts
export type DialogRequest
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `packages/harness-bridge/src/contract.ts:428-439` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

An item the harness streams (an assistant text) arrives as `item.added`, then as `item.updated` of the same id while
it grows; every item event carries the whole item.

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `packages/harness-bridge/src/contract.ts:24-31` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `packages/harness-bridge/src/contract.ts:398-407` · type · ×0 files · ×0 uses

```ts
export type HarnessCommand
```

<a id="interface-ImageId"></a>

**`ImageId`** · `packages/harness-bridge/src/contract.ts:17` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `packages/harness-bridge/src/contract.ts:362` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-InjectResult"></a>

**`InjectResult`** · `packages/harness-bridge/src/contract.ts:293-299` · type · ×0 files · ×0 uses

```ts
export type InjectResult
```

Where an injection went.

<a id="interface-InjectedContext"></a>

**`InjectedContext`** · `packages/harness-bridge/src/contract.ts:281-290` · type · ×0 files · ×0 uses

```ts
export type InjectedContext
```

A text for the session's agent that did not come from the user, with a one-line summary for the user.

<a id="interface-InjectionOutcome"></a>

**`InjectionOutcome`** · `packages/harness-bridge/src/contract.ts:278` · type · ×0 files · ×0 uses

```ts
export type InjectionOutcome
```

How the user should read the injection's summary.

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `packages/harness-bridge/src/contract.ts:256` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-Model"></a>

**`Model`** · `packages/harness-bridge/src/contract.ts:177` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `packages/harness-bridge/src/contract.ts:303` · type · ×0 files · ×0 uses

```ts
export type NamedTokenCount
```

One named row inside a part (a tool, a skill).

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `packages/harness-bridge/src/contract.ts:261-265` · type · ×0 files · ×0 uses

```ts
export type NoticeAction
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `packages/harness-bridge/src/contract.ts:269` · type · ×0 files · ×0 uses

```ts
export type PendingMessage
```

A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up.

<a id="interface-PiExtras"></a>

**`PiExtras`** · `packages/harness-bridge/src/contract.ts:72-92` · type · ×0 files · ×0 uses

```ts
export type PiExtras
```

The `extras` value a Pi harness (`pi-bare`) reads.

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/harness-bridge/src/contract.ts:462-469` · type · ×0 files · ×0 uses

```ts
export type RunEnd
```

<a id="interface-RunEndDecision"></a>

**`RunEndDecision`** · `packages/harness-bridge/src/contract.ts:470` · type · ×0 files · ×0 uses

```ts
export type RunEndDecision
```

<a id="interface-RunUsage"></a>

**`RunUsage`** · `packages/harness-bridge/src/contract.ts:472-481` · type · ×0 files · ×0 uses

```ts
export type RunUsage
```

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `packages/harness-bridge/src/contract.ts:239` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `packages/harness-bridge/src/contract.ts:301` · type · ×0 files · ×0 uses

```ts
export type TokenCount
```

<a id="interface-ToolCallRequest"></a>

**`ToolCallRequest`** · `packages/harness-bridge/src/contract.ts:442-458` · type · ×0 files · ×0 uses

```ts
export type ToolCallRequest
```

A tool call of a gated session, put to `RunHooks.beforeTool` before it runs.

<a id="interface-ToolDecision"></a>

**`ToolDecision`** · `packages/harness-bridge/src/contract.ts:460` · type · ×0 files · ×0 uses

```ts
export type ToolDecision
```

A denied call does not run: its `tool_result` is an error whose output holds `reason`.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `packages/harness-bridge/src/contract.ts:250-253` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `packages/harness-bridge/src/contract.ts:243-249` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UnappliedDefinitionField"></a>

**`UnappliedDefinitionField`** · `packages/harness-bridge/src/contract.ts:65-69` · type · ×0 files · ×0 uses

```ts
export type UnappliedDefinitionField
```

A top-level field of an agent definition that a harness cannot apply.

<a id="interface-UsageDecision"></a>

**`UsageDecision`** · `packages/harness-bridge/src/contract.ts:482` · type · ×0 files · ×0 uses

```ts
export type UsageDecision
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `packages/harness-bridge/src/contract.ts:179` · type · ×0 files · ×0 uses

```ts
export type UsageMeter
```
