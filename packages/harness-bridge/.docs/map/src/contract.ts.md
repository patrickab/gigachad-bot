# `src/contract.ts`

The engine contract: every type consumers and adapters compile against, EngineError, and the PiExtras path rules.

Defines Engine, AgentDefinition, RunHooks, ToolCallRequest and the other contract types. Also holds the one home of the agent dir path rules (agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry) shared by the role loader and the adapters.

Provides:
- all contract types
- agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry
- RESERVED_AGENT_DIR_FILES rule: auth.json, models.json, models-store.json, mcp.json, settings.json are never copied in by the caller
- PiExtras.codemode: optional flag that turns Pi's built-in codemode tool on for the session (default off)
- parentCallId (optional) on the tool_call and tool_result TranscriptItem members and on ToolCallRequest: the callId of the tool_call whose tool made this nested call; absent on calls the agent made itself

Invariants:
- AgentDefinition.contextFiles: every adapter embeds one `<project_instructions path>` block per file after the system prompt
- A nested call's tool_call and tool_result items and its ToolCallRequest carry the same parentCallId; its items lie between its parent's tool_call and tool_result; input is null / output is empty when the harness keeps less of a nested call
- Comments on parentCallId name no harness; only the PiExtras.codemode comment names Pi or codemode

## Directory

- [`src/`](../src.md)

## Imported by

- [`src/index.ts`](index.ts.md)
- [`src/pi/catalogue.ts`](pi/catalogue.ts.md)
- [`src/pi/marks.ts`](pi/marks.ts.md)
- [`src/places/layer.ts`](places/layer.ts.md)
- [`src/places/layerFile.ts`](places/layerFile.ts.md)
- [`src/places/merge.ts`](places/merge.ts.md)
- [`src/places/types.ts`](places/types.ts.md)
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
| [`Json`](#interface-Json) | type | ×8 | ×19 |  | `src/contract.ts:20` |
| [`SessionId`](#interface-SessionId) | type | ×8 | ×40 |  | `src/contract.ts:14` |
| [`HarnessId`](#interface-HarnessId) | type | ×6 | ×11 |  | `src/contract.ts:12` |
| [`McpServer`](#interface-McpServer) | type | ×6 | ×8 |  | `src/contract.ts:201-204` |
| [`ModelId`](#interface-ModelId) | type | ×6 | ×9 |  | `src/contract.ts:13` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×6 | ×11 |  | `src/contract.ts:183` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×5 | ×8 | `browser`: the engine's own browser for the session's agent, watched through `Engine.browser`. | `src/contract.ts:190-200` |
| [`EngineError`](#interface-EngineError) | class | ×4 | ×17 | The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation the… | `src/contract.ts:165-181` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×3 | ×4 |  | `src/contract.ts:205-220` |
| [`Engine`](#interface-Engine) | interface | ×3 | ×6 | - Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another | `src/contract.ts:531-665` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×3 | ×7 |  | `src/contract.ts:21` |
| [`Notice`](#interface-Notice) | type | ×3 | ×5 |  | `src/contract.ts:280` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×2 | ×3 |  | `src/contract.ts:222-246` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `src/contract.ts:33-70` |
| [`ContextBlock`](#interface-ContextBlock) | type | ×1 | ×1 |  | `src/contract.ts:250` |
| [`Harness`](#interface-Harness) | type | ×1 | ×1 |  | `src/contract.ts:186` |
| [`RunHooks`](#interface-RunHooks) | type | ×1 | ×1 | Callbacks a client registers for a session on its Engine connection (`createSession`'s `hooks`, `attachHooks`). | `src/contract.ts:516-524` |
| [`StatusLine`](#interface-StatusLine) | type | ×1 | ×1 | `text: null`: the line with this `key` (per origin) is cleared. | `src/contract.ts:273` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×1 | ×2 |  | `src/contract.ts:377-407` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×3 |  | `src/contract.ts:15` |
| [`UserContent`](#interface-UserContent) | type | ×1 | ×1 |  | `src/contract.ts:249` |
| [`agentDirEntryIssue`](#interface-agentDirEntryIssue) | function | ×1 | ×1 | Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid. | `src/contract.ts:126-131` |
| [`agentDirFileIssue`](#interface-agentDirFileIssue) | function | ×1 | ×1 | Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid. | `src/contract.ts:134-140` |
| [`overlappingAgentDirEntry`](#interface-overlappingAgentDirEntry) | function | ×1 | ×1 | The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does. | `src/contract.ts:143-152` |
| [`Awaitable`](#interface-Awaitable) | type | ×0 | ×0 |  | `src/contract.ts:507` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `src/contract.ts:410` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `src/contract.ts:16` |
| [`ConflictReason`](#interface-ConflictReason) | type | ×0 | ×0 | Why an operation refused with `conflict`, where the operation names one. `open_elsewhere`: the session has a writer… | `src/contract.ts:158` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×0 | ×0 | Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present… | `src/contract.ts:322-356` |
| [`ContextFold`](#interface-ContextFold) | type | ×0 | ×0 | One fold: `from` / `to` are transcript item ids, an inclusive range. | `src/contract.ts:359-374` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `src/contract.ts:409` |
| [`Cursor`](#interface-Cursor) | type | ×0 | ×0 |  | `src/contract.ts:18` |
| [`DialogAnswer`](#interface-DialogAnswer) | type | ×0 | ×0 | `value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer. | `src/contract.ts:444` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×0 | ×0 |  | `src/contract.ts:431-442` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 | An item the harness streams (an assistant text) arrives as `item.added`, then as `item.updated` of the same id while it… | `src/contract.ts:450-462` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `src/contract.ts:24-31` |
| [`FileDiff`](#interface-FileDiff) | type | ×0 | ×0 |  | `src/contract.ts:411-417` |
| [`HarnessCommand`](#interface-HarnessCommand) | type | ×0 | ×0 |  | `src/contract.ts:420-429` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `src/contract.ts:17` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `src/contract.ts:376` |
| [`InjectResult`](#interface-InjectResult) | type | ×0 | ×0 | Where an injection went. | `src/contract.ts:307-313` |
| [`InjectedContext`](#interface-InjectedContext) | type | ×0 | ×0 | A text for the session's agent that did not come from the user, with a one-line summary for the user. | `src/contract.ts:295-304` |
| [`InjectionOutcome`](#interface-InjectionOutcome) | type | ×0 | ×0 | How the user should read the injection's summary. | `src/contract.ts:292` |
| [`InjectionSource`](#interface-InjectionSource) | type | ×0 | ×0 | Who injected a context: a background process the consumer runs, a tool of a tool server, or the consumer itself. | `src/contract.ts:286-289` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `src/contract.ts:270` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `src/contract.ts:185` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | type | ×0 | ×0 | One named row inside a part (a tool, a skill). | `src/contract.ts:317` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×0 | ×0 |  | `src/contract.ts:275-279` |
| [`Page`](#interface-Page) | type | ×0 | ×0 |  | `src/contract.ts:22` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×0 | ×0 | A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up. | `src/contract.ts:283` |
| [`PiExtras`](#interface-PiExtras) | type | ×0 | ×0 | The `extras` value a Pi harness (`pi-bare`) reads. | `src/contract.ts:80-100` |
| [`ResyncResult`](#interface-ResyncResult) | type | ×0 | ×0 |  | `src/contract.ts:264-267` |
| [`RunEnd`](#interface-RunEnd) | type | ×0 | ×0 |  | `src/contract.ts:485-492` |
| [`RunEndDecision`](#interface-RunEndDecision) | type | ×0 | ×0 |  | `src/contract.ts:493` |
| [`RunUsage`](#interface-RunUsage) | type | ×0 | ×0 |  | `src/contract.ts:495-504` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `src/contract.ts:247` |
| [`SecretRequest`](#interface-SecretRequest) | type | ×0 | ×0 |  | `src/contract.ts:418` |
| [`TokenCount`](#interface-TokenCount) | type | ×0 | ×0 |  | `src/contract.ts:315` |
| [`ToolCallRequest`](#interface-ToolCallRequest) | type | ×0 | ×0 | A tool call of a gated session, put to `RunHooks.beforeTool` before it runs. | `src/contract.ts:465-481` |
| [`ToolDecision`](#interface-ToolDecision) | type | ×0 | ×0 | A denied call does not run: its `tool_result` is an error whose output holds `reason`. | `src/contract.ts:483` |
| [`TurnResult`](#interface-TurnResult) | type | ×0 | ×0 |  | `src/contract.ts:259-262` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `src/contract.ts:252-258` |
| [`UnappliedDefinitionField`](#interface-UnappliedDefinitionField) | type | ×0 | ×0 | A top-level field of an agent definition that a harness cannot apply. | `src/contract.ts:73-77` |
| [`UsageDecision`](#interface-UsageDecision) | type | ×0 | ×0 |  | `src/contract.ts:505` |
| [`UsageMeter`](#interface-UsageMeter) | type | ×0 | ×0 |  | `src/contract.ts:187` |

<a id="interface-Json"></a>

**`Json`** · `src/contract.ts:20` · type · ×8 files · ×19 uses

```ts
export type Json
```

<a id="interface-SessionId"></a>

**`SessionId`** · `src/contract.ts:14` · type · ×8 files · ×40 uses

```ts
export type SessionId
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `src/contract.ts:12` · type · ×6 files · ×11 uses

```ts
export type HarnessId
```

<a id="interface-McpServer"></a>

**`McpServer`** · `src/contract.ts:201-204` · type · ×6 files · ×8 uses

```ts
export type McpServer
```

<a id="interface-ModelId"></a>

**`ModelId`** · `src/contract.ts:13` · type · ×6 files · ×9 uses

```ts
export type ModelId
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `src/contract.ts:183` · type · ×6 files · ×11 uses

```ts
export type ThinkingLevel
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `src/contract.ts:190-200` · type · ×5 files · ×8 uses

```ts
export type BuiltinTool
```

`browser`: the engine's own browser for the session's agent, watched through `Engine.browser`.

<a id="interface-EngineError"></a>

**`EngineError`** · `src/contract.ts:165-181` · class · ×4 files · ×17 uses

```ts
export class EngineError extends Error
```

The only error an engine operation rejects with. An `unsupported` one carries either `capability` (an operation
the engine or harness lacks) or `field` and `harness` (a definition field that harness cannot apply). A `conflict`
one may carry `conflict`, where the operation names a reason.

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `src/contract.ts:205-220` · type · ×3 files · ×4 uses

```ts
export type AgentDefinition
```

<a id="interface-Engine"></a>

**`Engine`** · `src/contract.ts:531-665` · interface · ×3 files · ×6 uses

```ts
export interface Engine
```

- Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another
- An operation gated by a capability the session's harness lacks rejects `unsupported` with that capability before
  any other validation

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `src/contract.ts:21` · type · ×3 files · ×7 uses

```ts
export type JsonSchema
```

<a id="interface-Notice"></a>

**`Notice`** · `src/contract.ts:280` · type · ×3 files · ×5 uses

```ts
export type Notice
```

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `src/contract.ts:222-246` · type · ×2 files · ×3 uses

```ts
export type SessionSummary
```

<a id="interface-Capability"></a>

**`Capability`** · `src/contract.ts:33-70` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-ContextBlock"></a>

**`ContextBlock`** · `src/contract.ts:250` · type · ×1 files · ×1 uses

```ts
export type ContextBlock
```

<a id="interface-Harness"></a>

**`Harness`** · `src/contract.ts:186` · type · ×1 files · ×1 uses

```ts
export type Harness
```

<a id="interface-RunHooks"></a>

**`RunHooks`** · `src/contract.ts:516-524` · type · ×1 files · ×1 uses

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

**`StatusLine`** · `src/contract.ts:273` · type · ×1 files · ×1 uses

```ts
export type StatusLine
```

`text: null`: the line with this `key` (per origin) is cleared.

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `src/contract.ts:377-407` · type · ×1 files · ×2 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnId"></a>

**`TurnId`** · `src/contract.ts:15` · type · ×1 files · ×3 uses

```ts
export type TurnId
```

<a id="interface-UserContent"></a>

**`UserContent`** · `src/contract.ts:249` · type · ×1 files · ×1 uses

```ts
export type UserContent
```

<a id="interface-agentDirEntryIssue"></a>

**`agentDirEntryIssue`** · `src/contract.ts:126-131` · function · ×1 files · ×1 uses

```ts
export function agentDirEntryIssue(entry: string): string | null
```

Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid.

<a id="interface-agentDirFileIssue"></a>

**`agentDirFileIssue`** · `src/contract.ts:134-140` · function · ×1 files · ×1 uses

```ts
export function agentDirFileIssue(path: string): string | null
```

Why `path` is no valid `PiExtras.agentDirFiles` key (and no valid `agentDirCopies` entry), or `null` when it is valid.

<a id="interface-overlappingAgentDirEntry"></a>

**`overlappingAgentDirEntry`** · `src/contract.ts:143-152` · function · ×1 files · ×1 uses

```ts
export function overlappingAgentDirEntry(path: string, entries: string[]): string | null
```

The first of `entries` (an `agentDirEntries` list) that `path` equals, lies under or contains, or `null` when none does.

<a id="interface-Awaitable"></a>

**`Awaitable`** · `src/contract.ts:507` · type · ×0 files · ×0 uses

```ts
export type Awaitable<T>
```

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `src/contract.ts:410` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `src/contract.ts:16` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ConflictReason"></a>

**`ConflictReason`** · `src/contract.ts:158` · type · ×0 files · ×0 uses

```ts
export type ConflictReason
```

Why an operation refused with `conflict`, where the operation names one. `open_elsewhere`: the session has a writer
outside the engine.

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `src/contract.ts:322-356` · type · ×0 files · ×0 uses

```ts
export type ContextBreakdown
```

Detail fields (`tools` rows, `skills`, `conversationParts`, `compactionReserveTokens`) are optional and present
wherever the engine has the data, for every harness alike. Rows of a part sum to at most that part's `tokens`.

<a id="interface-ContextFold"></a>

**`ContextFold`** · `src/contract.ts:359-374` · type · ×0 files · ×0 uses

```ts
export type ContextFold
```

One fold: `from` / `to` are transcript item ids, an inclusive range.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `src/contract.ts:409` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-Cursor"></a>

**`Cursor`** · `src/contract.ts:18` · type · ×0 files · ×0 uses

```ts
export type Cursor
```

<a id="interface-DialogAnswer"></a>

**`DialogAnswer`** · `src/contract.ts:444` · type · ×0 files · ×0 uses

```ts
export type DialogAnswer
```

`value`: one of a select's options, or an input's text; `confirmed`: a confirm's answer.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `src/contract.ts:431-442` · type · ×0 files · ×0 uses

```ts
export type DialogRequest
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `src/contract.ts:450-462` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

An item the harness streams (an assistant text) arrives as `item.added`, then as `item.updated` of the same id while
it grows; every item event carries the whole item.

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `src/contract.ts:24-31` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-FileDiff"></a>

**`FileDiff`** · `src/contract.ts:411-417` · type · ×0 files · ×0 uses

```ts
export type FileDiff
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `src/contract.ts:420-429` · type · ×0 files · ×0 uses

```ts
export type HarnessCommand
```

<a id="interface-ImageId"></a>

**`ImageId`** · `src/contract.ts:17` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `src/contract.ts:376` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-InjectResult"></a>

**`InjectResult`** · `src/contract.ts:307-313` · type · ×0 files · ×0 uses

```ts
export type InjectResult
```

Where an injection went.

<a id="interface-InjectedContext"></a>

**`InjectedContext`** · `src/contract.ts:295-304` · type · ×0 files · ×0 uses

```ts
export type InjectedContext
```

A text for the session's agent that did not come from the user, with a one-line summary for the user.

<a id="interface-InjectionOutcome"></a>

**`InjectionOutcome`** · `src/contract.ts:292` · type · ×0 files · ×0 uses

```ts
export type InjectionOutcome
```

How the user should read the injection's summary.

<a id="interface-InjectionSource"></a>

**`InjectionSource`** · `src/contract.ts:286-289` · type · ×0 files · ×0 uses

```ts
export type InjectionSource
```

Who injected a context: a background process the consumer runs, a tool of a tool server, or the consumer itself.

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `src/contract.ts:270` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-Model"></a>

**`Model`** · `src/contract.ts:185` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `src/contract.ts:317` · type · ×0 files · ×0 uses

```ts
export type NamedTokenCount
```

One named row inside a part (a tool, a skill).

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `src/contract.ts:275-279` · type · ×0 files · ×0 uses

```ts
export type NoticeAction
```

<a id="interface-Page"></a>

**`Page`** · `src/contract.ts:22` · type · ×0 files · ×0 uses

```ts
export type Page<T>
```

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `src/contract.ts:283` · type · ×0 files · ×0 uses

```ts
export type PendingMessage
```

A message sent with delivery `steer` or `queue` that the harness has not read yet. `queue` = follow-up.

<a id="interface-PiExtras"></a>

**`PiExtras`** · `src/contract.ts:80-100` · type · ×0 files · ×0 uses

```ts
export type PiExtras
```

The `extras` value a Pi harness (`pi-bare`) reads.

<a id="interface-ResyncResult"></a>

**`ResyncResult`** · `src/contract.ts:264-267` · type · ×0 files · ×0 uses

```ts
export type ResyncResult
```

<a id="interface-RunEnd"></a>

**`RunEnd`** · `src/contract.ts:485-492` · type · ×0 files · ×0 uses

```ts
export type RunEnd
```

<a id="interface-RunEndDecision"></a>

**`RunEndDecision`** · `src/contract.ts:493` · type · ×0 files · ×0 uses

```ts
export type RunEndDecision
```

<a id="interface-RunUsage"></a>

**`RunUsage`** · `src/contract.ts:495-504` · type · ×0 files · ×0 uses

```ts
export type RunUsage
```

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `src/contract.ts:247` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-SecretRequest"></a>

**`SecretRequest`** · `src/contract.ts:418` · type · ×0 files · ×0 uses

```ts
export type SecretRequest
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `src/contract.ts:315` · type · ×0 files · ×0 uses

```ts
export type TokenCount
```

<a id="interface-ToolCallRequest"></a>

**`ToolCallRequest`** · `src/contract.ts:465-481` · type · ×0 files · ×0 uses

```ts
export type ToolCallRequest
```

A tool call of a gated session, put to `RunHooks.beforeTool` before it runs.

<a id="interface-ToolDecision"></a>

**`ToolDecision`** · `src/contract.ts:483` · type · ×0 files · ×0 uses

```ts
export type ToolDecision
```

A denied call does not run: its `tool_result` is an error whose output holds `reason`.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `src/contract.ts:259-262` · type · ×0 files · ×0 uses

```ts
export type TurnResult
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `src/contract.ts:252-258` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UnappliedDefinitionField"></a>

**`UnappliedDefinitionField`** · `src/contract.ts:73-77` · type · ×0 files · ×0 uses

```ts
export type UnappliedDefinitionField
```

A top-level field of an agent definition that a harness cannot apply.

<a id="interface-UsageDecision"></a>

**`UsageDecision`** · `src/contract.ts:505` · type · ×0 files · ×0 uses

```ts
export type UsageDecision
```

<a id="interface-UsageMeter"></a>

**`UsageMeter`** · `src/contract.ts:187` · type · ×0 files · ×0 uses

```ts
export type UsageMeter
```
