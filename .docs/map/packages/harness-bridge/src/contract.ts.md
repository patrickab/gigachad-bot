# `packages/harness-bridge/src/contract.ts`

Defines the engine contract: every operation, data type and error apps use to run and follow agent sessions.

The one description of what an agent engine does, so gigachad-bot and agent-factory call an engine without knowing how its agent program works; to connect, both still name the Pi engine. Engines implement it, consumers compile against it, and the conformance suite tests a large part of what its comments promise. What not every harness (agent program) can do is a named capability that callers can check first.

Consumes:
- The sign-in type of a connector definition, for the login an MCP server can ask the harness to add

Provides:
- The meaning and guarantees of each engine operation, written in doc comments that the conformance suite asserts in part
- One error type for every rejected operation, with a code and, where it applies, the missing capability, the refused definition field or the conflict reason
- Structured output: `send` takes an `outputSchema` (capability `structuredOutput`) and the turn result carries `output` or fails `output_missing` / `output_invalid`; `btw` takes one too, `handoff` requires a schema
- Sending at most once per caller's key (`sendOnce`, to an idle session) and looking up the turn a key started (`sentTurn`), so a send without an answer can be repeated
- The settings a role may hand to Pi, and the shared rules for which paths of Pi's agent dir may be linked or copied into a thread; the Pi engine adds refusals of its own
- The event, item and data types the frontend derives its thread types from, by a types-only import

Invariants:
- An operation whose capability the harness lacks rejects `unsupported` before any other validation
- A cursor resumes only the kind of event scope it came from (one session, or all)
- The all-sessions event scope carries only session updates and deletions and the start and end of dialogs: a consumer of it hears of no item or turn event
- Every dialog request is followed by exactly one dialog end, unless the engine's service ended in between
- A session subscription without a cursor gets the items still being written (whole, as `item.updated`), its live values and its still open dialogs, never an ended one; `transcript` leaves unfinished items out
- A subscription with a cursor gets the events after it, besides the live values
- `item.added` and `item.updated` carry the whole item; `item.appended` (a streamed assistant or reasoning text) carries only added text and its offset, and a consumer that lacks the item or that much of its text ignores it
- A finished item that had an `item.appended` arrives once more whole as `item.updated`, so a consumer ignoring `item.appended` still ends with the right item
- Live events (current activity, output of a running tool call) are in no replay; each replaces the value before it, and every value is `null` once the turn ended
- `btw` (a side question) and `handoff` (the work as a value of a schema) add nothing to the conversation, and no tool runs for a `btw`
- `setAgent`, `moveSession`, `sessionUsage`, `sendOnce` and `sentTurn` need no capability, so every engine has to implement them
- Whether a session has `beforeTool` (gated for life) and `afterStep` is fixed at `createSession`; `attachHooks` rejects `invalid_input` unless each is given exactly for such sessions
- A file copied into the agent dir must not equal, contain or lie under a linked entry
- After a read-only `moveSession`, no process started for the session can change the workspace until the next move; where that cannot be enforced the turn fails
- `toolLimit` of a definition leaves a tool outside it neither declared to the model nor callable, from another tool's script too; an engine service too old to know the field ignores it
- A `ToolDecision` allowance with `input` replaces the call's whole input
- A listing's `skip` leaves out the first entries and `nextCursor` goes on from the page's end; `skip` with `cursor`, or a `skip` that is no whole number of 0 or more, rejects `invalid_input`
- A hidden session is only left out of what a consumer shows: every operation works on it by its id
- An MCP server's `signIn` names how the harness adds its stored login; the definition never holds a secret
- An injection with a `key` resolves only once the session's stored conversation holds it, and is not added again while that conversation holds the key, rewound, folded or compacted parts included (`into: "held"`); repeating the call with the same key is safe
- A `sendOnce` resolves only once the stored conversation holds the message; a later call with the key adds and starts nothing, whatever its message says, and a rewind past the message frees the key
- Once `awaitTurn` resolved, and from the turn's `turn.ended` on, the transcript holds every item of the turn with its outputs, the usage figures include it and the session takes the next `send`; only what is added afterwards arrives later
- `attachHooks` takes hooks without `alsoTools` (`AttachedRunHooks`): which calls are gated is fixed at `createSession`

Facts:
- A message the harness refuses to start a turn with, e.g. without a login, makes `send` reject `conflict` without a conflict reason
- A Pi session's `withholdsSecrets` is on by default, also without `extras` or an agent definition; it hides variables from shell commands but not from the Pi process, so it is no sandbox
- An older engine service sends no `item.appended`, only whole `item.updated`
- The contract has no field for a tool choice or for provider-enforced output: how a harness gets a schema answered is its own matter
- Role and place files cannot set an MCP server's `description`, `isOnDemand` or `signIn`: they refuse unknown server fields
- A session's summed usage counts only completed turns of the current conversation: turns removed by a rewind, the running turn and failed or interrupted turns are missing from it
- The usage of `btw` and `handoff` is in no turn's or session's usage: a caller that does not count it loses it
- `btw` and `handoff` resolve `failed` when the model gives no usable answer; they reject for an unknown session or invalid input
- A tool result's `diff` and `card` are for people only and never part of what the agent read; a `card` is opaque JSON whose shape only the tool and the consumer know
- While the agent still writes a tool call, the item's `input` can lack fields or hold cut-off ones
- A tool call's `name` is the harness's own, so an MCP tool's name carries the harness's prefix
- The frontend's thread types are derived from this file as JSON carries them (`src/frontend/lib/domain/threads.ts`), so a type change here reaches the frontend's type check
- The code `outdated` means the running service is too old for the operation; a client that may replace the service does so once it is idle, one connected with `runningServiceOnly` does not, and the call can then be repeated
- `moveSession` without `readOnly` makes a read-only session writable again
- The Pi settings type and its path validators are the accepted exception to the rule that nothing engine-specific appears here
- Of the names inside the agent dir, the validators here refuse for linked entries only a top-level `settings.json` and for copied files also the auth, model and MCP files; the Pi engine refuses both kinds at or under each of these names and `bin`
- The reserved file names are refused only at the top level of the agent dir, not in a subdirectory
- Rewinding restores workspace files by default, so on a harness without `fileRestore` a call must pass `restoreFiles: false`
- Ids are branded strings: one made from a plain string needs a cast
- An unread injected context that a user's interrupt overtakes stays in the conversation only on harnesses with `idleContext`
- A nested tool call can have `null` input and an empty output when the harness did not keep them
- A step held by `afterStep` has no time limit while a connection with the hook is there; when its connection ends and none attaches within a grace period, the turn ends `interrupted`
- `resourceUsage` answers `null` when no process of the session runs, and a figure that cannot be told apart is `null`
- Model requests cover the current conversation only, those of failed and interrupted turns included, unlike a session's summed usage

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/connectors/connector.ts`](connectors/connector.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/layerKinds.ts`](agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/agents/registry.ts`](agents/registry.ts.md)
- [`packages/harness-bridge/src/agents/types.ts`](agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](connectors/connector.ts.md)
- [`packages/harness-bridge/src/connectors/connectorAt.ts`](connectors/connectorAt.ts.md)
- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](connectors/connectorKinds.ts.md)
- [`packages/harness-bridge/src/connectors/serverSignIn.ts`](connectors/serverSignIn.ts.md)
- [`packages/harness-bridge/src/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/claudeBundle.ts`](library/claudeBundle.ts.md)
- [`packages/harness-bridge/src/library/claudeMcpServers.ts`](library/claudeMcpServers.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](library/library.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](library/storage.ts.md)
- [`packages/harness-bridge/src/messagePools/delivery.ts`](messagePools/delivery.ts.md)
- [`packages/harness-bridge/src/messagePools/index.ts`](messagePools/index.ts.md)
- [`packages/harness-bridge/src/messagePools/newMessage.ts`](messagePools/newMessage.ts.md)
- [`packages/harness-bridge/src/messagePools/sessionDelivery.ts`](messagePools/sessionDelivery.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](messagePools/store.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](messagePools/tool.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](messagePools/types.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](pi/catalogue.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](pi/marks.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](places/layer.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/merge.ts`](places/merge.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](places/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](roles/role.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](roles/runRole.ts.md)
- [`packages/harness-bridge/src/skills/skills.ts`](skills/skills.ts.md)
- [`packages/harness-bridge/src/subagents/index.ts`](subagents/index.ts.md)
- [`packages/harness-bridge/src/subagents/report.ts`](subagents/report.ts.md)
- [`packages/harness-bridge/src/subagents/store.ts`](subagents/store.ts.md)
- [`packages/harness-bridge/src/subagents/types.ts`](subagents/types.ts.md)
- [`packages/harness-bridge/src/tools/callOrder.ts`](tools/callOrder.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](tools/mcp.ts.md)
- [`packages/harness-bridge/src/tools/sessionEvents.ts`](tools/sessionEvents.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tools/tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](tools/toolServer.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](tools/types.ts.md)
- [`packages/harness-bridge/src/values.ts`](values.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../src/frontend/lib/domain/threads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EngineError`](#interface-EngineError) | class | ×23 | ×66 | The only error an engine operation rejects with. An `unsupported` one has either `capability` or `field` and `harness`. | `packages/harness-bridge/src/contract.ts:183-202` |
| [`Json`](#interface-Json) | type | ×16 | ×42 |  | `packages/harness-bridge/src/contract.ts:18` |
| [`SessionId`](#interface-SessionId) | type | ×14 | ×71 |  | `packages/harness-bridge/src/contract.ts:12` |
| [`HarnessId`](#interface-HarnessId) | type | ×11 | ×20 |  | `packages/harness-bridge/src/contract.ts:10` |
| [`ModelId`](#interface-ModelId) | type | ×10 | ×14 |  | `packages/harness-bridge/src/contract.ts:11` |
| [`ThinkingLevel`](#interface-ThinkingLevel) | type | ×9 | ×15 |  | `packages/harness-bridge/src/contract.ts:204` |
| [`BuiltinTool`](#interface-BuiltinTool) | type | ×8 | ×13 | `browser`: a browser the engine itself gives the session's agent, not a tool of the harness. | `packages/harness-bridge/src/contract.ts:210-220` |
| [`McpServer`](#interface-McpServer) | type | ×8 | ×14 |  | `packages/harness-bridge/src/contract.ts:221-234` |
| [`AgentDefinition`](#interface-AgentDefinition) | type | ×6 | ×7 |  | `packages/harness-bridge/src/contract.ts:235-257` |
| [`Engine`](#interface-Engine) | interface | ×6 | ×7 | - Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another | `packages/harness-bridge/src/contract.ts:734-946` |
| [`InjectedContext`](#interface-InjectedContext) | type | ×2 | ×2 | A text for the session's agent that did not come from the user, with a one-line summary for the user. | `packages/harness-bridge/src/contract.ts:371-386` |
| [`Notice`](#interface-Notice) | type | ×2 | ×3 |  | `packages/harness-bridge/src/contract.ts:338` |
| [`SessionVisibility`](#interface-SessionVisibility) | type | ×2 | ×3 | Whether a consumer shows the session among the user's own; `hidden` is for one a program runs for itself, e.g. a… | `packages/harness-bridge/src/contract.ts:263` |
| [`TurnResult`](#interface-TurnResult) | type | ×2 | ×2 |  | `packages/harness-bridge/src/contract.ts:307-310` |
| [`Capability`](#interface-Capability) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:43-84` |
| [`Cursor`](#interface-Cursor) | type | ×1 | ×3 |  | `packages/harness-bridge/src/contract.ts:16` |
| [`InjectionSource`](#interface-InjectionSource) | type | ×1 | ×1 | Who injected a context. | `packages/harness-bridge/src/contract.ts:362-366` |
| [`JsonSchema`](#interface-JsonSchema) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:19` |
| [`Page`](#interface-Page) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:20` |
| [`RunHooks`](#interface-RunHooks) | type | ×1 | ×1 | Callbacks a client registers for a session on its connection, until `deleteSession` or `close`. | `packages/harness-bridge/src/contract.ts:699-722` |
| [`SessionSummary`](#interface-SessionSummary) | type | ×1 | ×1 |  | `packages/harness-bridge/src/contract.ts:265-295` |
| [`StatusLine`](#interface-StatusLine) | type | ×1 | ×1 | `text: null`: the line with this `key` (per origin) is cleared. | `packages/harness-bridge/src/contract.ts:331` |
| [`TurnId`](#interface-TurnId) | type | ×1 | ×2 |  | `packages/harness-bridge/src/contract.ts:13` |
| [`agentDirEntryIssue`](#interface-agentDirEntryIssue) | function | ×1 | ×1 | Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid. | `packages/harness-bridge/src/contract.ts:148-153` |
| [`agentDirFileIssue`](#interface-agentDirFileIssue) | function | ×1 | ×1 | Why `path` is no valid path in `PiExtras.agentDirFiles` or a role's `agentDirCopies`, or `null` when it is valid. | `packages/harness-bridge/src/contract.ts:156-162` |
| [`overlappingAgentDirEntry`](#interface-overlappingAgentDirEntry) | function | ×1 | ×1 | The first of `entries` that `path` equals, lies under or contains, or `null` when none does. | `packages/harness-bridge/src/contract.ts:165-174` |
| [`AttachedRunHooks`](#interface-AttachedRunHooks) | type | ×0 | ×0 | Hooks for a session that exists: which tool calls ask `decide` was fixed when it was created. | `packages/harness-bridge/src/contract.ts:725-727` |
| [`Awaitable`](#interface-Awaitable) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:697` |
| [`BtwResult`](#interface-BtwResult) | type | ×0 | ×0 | `usage` is in no turn's or session's usage: the caller counts it. | `packages/harness-bridge/src/contract.ts:313-322` |
| [`Checkpoint`](#interface-Checkpoint) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:532` |
| [`CheckpointId`](#interface-CheckpointId) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:14` |
| [`ConflictReason`](#interface-ConflictReason) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:176-180` |
| [`ContextBreakdown`](#interface-ContextBreakdown) | type | ×0 | ×0 | What fills a session's context window. The optional fields are there wherever the engine has the data, for every… | `packages/harness-bridge/src/contract.ts:420-454` |
| [`ContextFold`](#interface-ContextFold) | type | ×0 | ×0 | One fold: `from` / `to` are transcript item ids, an inclusive range. | `packages/harness-bridge/src/contract.ts:457-472` |
| [`ContextUsage`](#interface-ContextUsage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:531` |
| [`DialogAnswer`](#interface-DialogAnswer) | type | ×0 | ×0 | `value` is one of a select's options or an input's text. | `packages/harness-bridge/src/contract.ts:555` |
| [`DialogRequest`](#interface-DialogRequest) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:542-553` |
| [`EngineEvent`](#interface-EngineEvent) | type | ×0 | ×0 | `item.added` and `item.updated` carry the whole item. One the harness streams (an assistant or reasoning text) arrives… | `packages/harness-bridge/src/contract.ts:567-590` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:30-41` |
| [`HandoffResult`](#interface-HandoffResult) | type | ×0 | ×0 | `output` is valid against the asked schema. `usage` as in `BtwResult`. | `packages/harness-bridge/src/contract.ts:325` |
| [`Harness`](#interface-Harness) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:207` |
| [`HarnessCommand`](#interface-HarnessCommand) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:534-540` |
| [`ImageId`](#interface-ImageId) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:15` |
| [`ImageRef`](#interface-ImageRef) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:474` |
| [`InjectResult`](#interface-InjectResult) | type | ×0 | ×0 | Where an injection went. A `failed` session counts as idle. | `packages/harness-bridge/src/contract.ts:392-411` |
| [`InjectionOutcome`](#interface-InjectionOutcome) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:368` |
| [`ItemOrigin`](#interface-ItemOrigin) | type | ×0 | ×0 | Who set a status line or raised a notice. | `packages/harness-bridge/src/contract.ts:328` |
| [`LiveEvent`](#interface-LiveEvent) | type | ×0 | ×0 | What a session shows only while it happens (capability `liveProgress`): one value per kind, for `tool.output` per call,… | `packages/harness-bridge/src/contract.ts:598-601` |
| [`Model`](#interface-Model) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:206` |
| [`ModelRequest`](#interface-ModelRequest) | type | ×0 | ×0 | One request to the model within a turn: what it cost and how its answer ended. | `packages/harness-bridge/src/contract.ts:662-679` |
| [`NamedTokenCount`](#interface-NamedTokenCount) | type | ×0 | ×0 | One named row inside a part (a tool, a skill). | `packages/harness-bridge/src/contract.ts:415` |
| [`NoticeAction`](#interface-NoticeAction) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:333-337` |
| [`PageOptions`](#interface-PageOptions) | type | ×0 | ×0 | Which page of a listing: from its first entry on, unless `cursor` or `skip` is given. Giving both rejects… | `packages/harness-bridge/src/contract.ts:22-28` |
| [`PendingMessage`](#interface-PendingMessage) | type | ×0 | ×0 | A message sent with delivery `steer` or `queue` (a follow-up) that the agent has not taken yet. Until then it can be… | `packages/harness-bridge/src/contract.ts:344` |
| [`PiExtras`](#interface-PiExtras) | type | ×0 | ×0 | The `extras` value a Pi harness (`pi-bare`) reads. | `packages/harness-bridge/src/contract.ts:94-123` |
| [`ResourceUsage`](#interface-ResourceUsage) | type | ×0 | ×0 | What the session's processes, the children of its tools included, used since `since`; never what the engine's service… | `packages/harness-bridge/src/contract.ts:686-695` |
| [`RunEnd`](#interface-RunEnd) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:627-634` |
| [`RunEndDecision`](#interface-RunEndDecision) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:635-640` |
| [`RunStep`](#interface-RunStep) | type | ×0 | ×0 | A model answer whose tool calls all ended. | `packages/harness-bridge/src/contract.ts:643-650` |
| [`SearchMatch`](#interface-SearchMatch) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:296` |
| [`SendOnceResult`](#interface-SendOnceResult) | type | ×0 | ×0 | `turn`: the one the first `sendOnce` with the key started. `isRepeat`: this call added and started nothing. | `packages/harness-bridge/src/contract.ts:389` |
| [`SessionActivity`](#interface-SessionActivity) | type | ×0 | ×0 | What a running session does right now; `since` is when it began. | `packages/harness-bridge/src/contract.ts:347-359` |
| [`StepDecision`](#interface-StepDecision) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:651-659` |
| [`TokenCount`](#interface-TokenCount) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:413` |
| [`ToolCallRequest`](#interface-ToolCallRequest) | type | ×0 | ×0 | A tool call waiting for the decision of `RunHooks.beforeTool`; ids and `name` as in its `tool_call` item. | `packages/harness-bridge/src/contract.ts:604-617` |
| [`ToolDecision`](#interface-ToolDecision) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:618-625` |
| [`TranscriptItem`](#interface-TranscriptItem) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:475-529` |
| [`TurnUsage`](#interface-TurnUsage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:300-306` |
| [`UnappliedDefinitionField`](#interface-UnappliedDefinitionField) | type | ×0 | ×0 | A top-level field of an agent definition that a harness cannot apply. | `packages/harness-bridge/src/contract.ts:87-91` |
| [`UserContent`](#interface-UserContent) | type | ×0 | ×0 |  | `packages/harness-bridge/src/contract.ts:298` |

<a id="interface-EngineError"></a>

**`EngineError`** · `packages/harness-bridge/src/contract.ts:183-202` · class · ×23 files · ×66 uses

```ts
export class EngineError extends Error
```

The only error an engine operation rejects with. An `unsupported` one has either `capability` or `field` and `harness`.

<a id="interface-Json"></a>

**`Json`** · `packages/harness-bridge/src/contract.ts:18` · type · ×16 files · ×42 uses

```ts
export type Json
```

<a id="interface-SessionId"></a>

**`SessionId`** · `packages/harness-bridge/src/contract.ts:12` · type · ×14 files · ×71 uses

```ts
export type SessionId
```

<a id="interface-HarnessId"></a>

**`HarnessId`** · `packages/harness-bridge/src/contract.ts:10` · type · ×11 files · ×20 uses

```ts
export type HarnessId
```

<a id="interface-ModelId"></a>

**`ModelId`** · `packages/harness-bridge/src/contract.ts:11` · type · ×10 files · ×14 uses

```ts
export type ModelId
```

<a id="interface-ThinkingLevel"></a>

**`ThinkingLevel`** · `packages/harness-bridge/src/contract.ts:204` · type · ×9 files · ×15 uses

```ts
export type ThinkingLevel
```

<a id="interface-BuiltinTool"></a>

**`BuiltinTool`** · `packages/harness-bridge/src/contract.ts:210-220` · type · ×8 files · ×13 uses

```ts
export type BuiltinTool
```

`browser`: a browser the engine itself gives the session's agent, not a tool of the harness.

<a id="interface-McpServer"></a>

**`McpServer`** · `packages/harness-bridge/src/contract.ts:221-234` · type · ×8 files · ×14 uses

```ts
export type McpServer
```

<a id="interface-AgentDefinition"></a>

**`AgentDefinition`** · `packages/harness-bridge/src/contract.ts:235-257` · type · ×6 files · ×7 uses

```ts
export type AgentDefinition
```

<a id="interface-Engine"></a>

**`Engine`** · `packages/harness-bridge/src/contract.ts:734-946` · interface · ×6 files · ×7 uses

```ts
export interface Engine
```

- Every connection to one engine sees the same sessions, and a cursor of one connection resumes on another
- An operation gated by a capability the session's harness lacks rejects `unsupported` with that capability before
  any other validation

<a id="interface-InjectedContext"></a>

**`InjectedContext`** · `packages/harness-bridge/src/contract.ts:371-386` · type · ×2 files · ×2 uses

```ts
export type InjectedContext
```

A text for the session's agent that did not come from the user, with a one-line summary for the user.

<a id="interface-Notice"></a>

**`Notice`** · `packages/harness-bridge/src/contract.ts:338` · type · ×2 files · ×3 uses

```ts
export type Notice
```

<a id="interface-SessionVisibility"></a>

**`SessionVisibility`** · `packages/harness-bridge/src/contract.ts:263` · type · ×2 files · ×3 uses

```ts
export type SessionVisibility
```

Whether a consumer shows the session among the user's own; `hidden` is for one a program runs for itself, e.g. a
subagent. It guards nothing: every operation works on a hidden session by its id.

<a id="interface-TurnResult"></a>

**`TurnResult`** · `packages/harness-bridge/src/contract.ts:307-310` · type · ×2 files · ×2 uses

```ts
export type TurnResult
```

<a id="interface-Capability"></a>

**`Capability`** · `packages/harness-bridge/src/contract.ts:43-84` · type · ×1 files · ×1 uses

```ts
export type Capability
```

<a id="interface-Cursor"></a>

**`Cursor`** · `packages/harness-bridge/src/contract.ts:16` · type · ×1 files · ×3 uses

```ts
export type Cursor
```

<a id="interface-InjectionSource"></a>

**`InjectionSource`** · `packages/harness-bridge/src/contract.ts:362-366` · type · ×1 files · ×1 uses

```ts
export type InjectionSource
```

Who injected a context.

<a id="interface-JsonSchema"></a>

**`JsonSchema`** · `packages/harness-bridge/src/contract.ts:19` · type · ×1 files · ×1 uses

```ts
export type JsonSchema
```

<a id="interface-Page"></a>

**`Page`** · `packages/harness-bridge/src/contract.ts:20` · type · ×1 files · ×1 uses

```ts
export type Page<T>
```

<a id="interface-RunHooks"></a>

**`RunHooks`** · `packages/harness-bridge/src/contract.ts:699-722` · type · ×1 files · ×1 uses

```ts
export type RunHooks
```

Callbacks a client registers for a session on its connection, until `deleteSession` or `close`.

<a id="interface-SessionSummary"></a>

**`SessionSummary`** · `packages/harness-bridge/src/contract.ts:265-295` · type · ×1 files · ×1 uses

```ts
export type SessionSummary
```

<a id="interface-StatusLine"></a>

**`StatusLine`** · `packages/harness-bridge/src/contract.ts:331` · type · ×1 files · ×1 uses

```ts
export type StatusLine
```

`text: null`: the line with this `key` (per origin) is cleared.

<a id="interface-TurnId"></a>

**`TurnId`** · `packages/harness-bridge/src/contract.ts:13` · type · ×1 files · ×2 uses

```ts
export type TurnId
```

<a id="interface-agentDirEntryIssue"></a>

**`agentDirEntryIssue`** · `packages/harness-bridge/src/contract.ts:148-153` · function · ×1 files · ×1 uses

```ts
export function agentDirEntryIssue(entry: string): string | null
```

Why `entry` is no valid `PiExtras.agentDirEntries` entry, or `null` when it is valid.

<a id="interface-agentDirFileIssue"></a>

**`agentDirFileIssue`** · `packages/harness-bridge/src/contract.ts:156-162` · function · ×1 files · ×1 uses

```ts
export function agentDirFileIssue(path: string): string | null
```

Why `path` is no valid path in `PiExtras.agentDirFiles` or a role's `agentDirCopies`, or `null` when it is valid.

<a id="interface-overlappingAgentDirEntry"></a>

**`overlappingAgentDirEntry`** · `packages/harness-bridge/src/contract.ts:165-174` · function · ×1 files · ×1 uses

```ts
export function overlappingAgentDirEntry(path: string, entries: string[]): string | null
```

The first of `entries` that `path` equals, lies under or contains, or `null` when none does.

<a id="interface-AttachedRunHooks"></a>

**`AttachedRunHooks`** · `packages/harness-bridge/src/contract.ts:725-727` · type · ×0 files · ×0 uses

```ts
export type AttachedRunHooks
```

Hooks for a session that exists: which tool calls ask `decide` was fixed when it was created.

<a id="interface-Awaitable"></a>

**`Awaitable`** · `packages/harness-bridge/src/contract.ts:697` · type · ×0 files · ×0 uses

```ts
export type Awaitable<T>
```

<a id="interface-BtwResult"></a>

**`BtwResult`** · `packages/harness-bridge/src/contract.ts:313-322` · type · ×0 files · ×0 uses

```ts
export type BtwResult
```

`usage` is in no turn's or session's usage: the caller counts it.

<a id="interface-Checkpoint"></a>

**`Checkpoint`** · `packages/harness-bridge/src/contract.ts:532` · type · ×0 files · ×0 uses

```ts
export type Checkpoint
```

<a id="interface-CheckpointId"></a>

**`CheckpointId`** · `packages/harness-bridge/src/contract.ts:14` · type · ×0 files · ×0 uses

```ts
export type CheckpointId
```

<a id="interface-ConflictReason"></a>

**`ConflictReason`** · `packages/harness-bridge/src/contract.ts:176-180` · type · ×0 files · ×0 uses

```ts
export type ConflictReason
```

<a id="interface-ContextBreakdown"></a>

**`ContextBreakdown`** · `packages/harness-bridge/src/contract.ts:420-454` · type · ×0 files · ×0 uses

```ts
export type ContextBreakdown
```

What fills a session's context window. The optional fields are there wherever the engine has the data, for every
harness alike. Rows of a part sum to at most that part's `tokens`, largest first.

<a id="interface-ContextFold"></a>

**`ContextFold`** · `packages/harness-bridge/src/contract.ts:457-472` · type · ×0 files · ×0 uses

```ts
export type ContextFold
```

One fold: `from` / `to` are transcript item ids, an inclusive range.

<a id="interface-ContextUsage"></a>

**`ContextUsage`** · `packages/harness-bridge/src/contract.ts:531` · type · ×0 files · ×0 uses

```ts
export type ContextUsage
```

<a id="interface-DialogAnswer"></a>

**`DialogAnswer`** · `packages/harness-bridge/src/contract.ts:555` · type · ×0 files · ×0 uses

```ts
export type DialogAnswer
```

`value` is one of a select's options or an input's text.

<a id="interface-DialogRequest"></a>

**`DialogRequest`** · `packages/harness-bridge/src/contract.ts:542-553` · type · ×0 files · ×0 uses

```ts
export type DialogRequest
```

<a id="interface-EngineEvent"></a>

**`EngineEvent`** · `packages/harness-bridge/src/contract.ts:567-590` · type · ×0 files · ×0 uses

```ts
export type EngineEvent
```

`item.added` and `item.updated` carry the whole item. One the harness streams (an assistant or reasoning text) arrives
as `item.added`, and while it grows as `item.appended` (text was only added) or `item.updated` (any other change, and
all an older engine service sends).
- A finished item that had an `item.appended` always arrives once more whole, as `item.updated`: a consumer that
  ignores `item.appended` ends with the right item
- `item.appended` is replayed like the other item events
- A `{ session }` subscription without a cursor first gets each item still being written whole, as `item.updated` with
  the cursor of the last stored event; `transcript` leaves these items out

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `packages/harness-bridge/src/contract.ts:30-41` · type · ×0 files · ×0 uses

```ts
export type ErrorCode
```

<a id="interface-HandoffResult"></a>

**`HandoffResult`** · `packages/harness-bridge/src/contract.ts:325` · type · ×0 files · ×0 uses

```ts
export type HandoffResult
```

`output` is valid against the asked schema. `usage` as in `BtwResult`.

<a id="interface-Harness"></a>

**`Harness`** · `packages/harness-bridge/src/contract.ts:207` · type · ×0 files · ×0 uses

```ts
export type Harness
```

<a id="interface-HarnessCommand"></a>

**`HarnessCommand`** · `packages/harness-bridge/src/contract.ts:534-540` · type · ×0 files · ×0 uses

```ts
export type HarnessCommand
```

<a id="interface-ImageId"></a>

**`ImageId`** · `packages/harness-bridge/src/contract.ts:15` · type · ×0 files · ×0 uses

```ts
export type ImageId
```

<a id="interface-ImageRef"></a>

**`ImageRef`** · `packages/harness-bridge/src/contract.ts:474` · type · ×0 files · ×0 uses

```ts
export type ImageRef
```

<a id="interface-InjectResult"></a>

**`InjectResult`** · `packages/harness-bridge/src/contract.ts:392-411` · type · ×0 files · ×0 uses

```ts
export type InjectResult
```

Where an injection went. A `failed` session counts as idle.

<a id="interface-InjectionOutcome"></a>

**`InjectionOutcome`** · `packages/harness-bridge/src/contract.ts:368` · type · ×0 files · ×0 uses

```ts
export type InjectionOutcome
```

<a id="interface-ItemOrigin"></a>

**`ItemOrigin`** · `packages/harness-bridge/src/contract.ts:328` · type · ×0 files · ×0 uses

```ts
export type ItemOrigin
```

Who set a status line or raised a notice.

<a id="interface-LiveEvent"></a>

**`LiveEvent`** · `packages/harness-bridge/src/contract.ts:598-601` · type · ×0 files · ×0 uses

```ts
export type LiveEvent
```

What a session shows only while it happens (capability `liveProgress`): one value per kind, for `tool.output` per
call, that every event replaces whole. `null`: there is none any more, as for all of them once the turn ended.
- Never replayed: a subscription gets the values of that moment, right after what its cursor replays
- Its cursor is that of the last stored event, so resuming from it misses nothing

<a id="interface-Model"></a>

**`Model`** · `packages/harness-bridge/src/contract.ts:206` · type · ×0 files · ×0 uses

```ts
export type Model
```

<a id="interface-ModelRequest"></a>

**`ModelRequest`** · `packages/harness-bridge/src/contract.ts:662-679` · type · ×0 files · ×0 uses

```ts
export type ModelRequest
```

One request to the model within a turn: what it cost and how its answer ended.

<a id="interface-NamedTokenCount"></a>

**`NamedTokenCount`** · `packages/harness-bridge/src/contract.ts:415` · type · ×0 files · ×0 uses

```ts
export type NamedTokenCount
```

One named row inside a part (a tool, a skill).

<a id="interface-NoticeAction"></a>

**`NoticeAction`** · `packages/harness-bridge/src/contract.ts:333-337` · type · ×0 files · ×0 uses

```ts
export type NoticeAction
```

<a id="interface-PageOptions"></a>

**`PageOptions`** · `packages/harness-bridge/src/contract.ts:22-28` · type · ×0 files · ×0 uses

```ts
export type PageOptions
```

Which page of a listing: from its first entry on, unless `cursor` or `skip` is given. Giving both rejects `invalid_input`.

<a id="interface-PendingMessage"></a>

**`PendingMessage`** · `packages/harness-bridge/src/contract.ts:344` · type · ×0 files · ×0 uses

```ts
export type PendingMessage
```

A message sent with delivery `steer` or `queue` (a follow-up) that the agent has not taken yet. Until then it can be
taken back (`takeBackPending`) and a follow-up made a steer (`steerPending`).

<a id="interface-PiExtras"></a>

**`PiExtras`** · `packages/harness-bridge/src/contract.ts:94-123` · type · ×0 files · ×0 uses

```ts
export type PiExtras
```

The `extras` value a Pi harness (`pi-bare`) reads.

<a id="interface-ResourceUsage"></a>

**`ResourceUsage`** · `packages/harness-bridge/src/contract.ts:686-695` · type · ×0 files · ×0 uses

```ts
export type ResourceUsage
```

What the session's processes, the children of its tools included, used since `since`; never what the engine's service
did. A figure that cannot be told apart is null, never an estimate or zero. CPU and peaks never fall while `since`
stays the same.

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/harness-bridge/src/contract.ts:627-634` · type · ×0 files · ×0 uses

```ts
export type RunEnd
```

<a id="interface-RunEndDecision"></a>

**`RunEndDecision`** · `packages/harness-bridge/src/contract.ts:635-640` · type · ×0 files · ×0 uses

```ts
export type RunEndDecision
```

<a id="interface-RunStep"></a>

**`RunStep`** · `packages/harness-bridge/src/contract.ts:643-650` · type · ×0 files · ×0 uses

```ts
export type RunStep
```

A model answer whose tool calls all ended.

<a id="interface-SearchMatch"></a>

**`SearchMatch`** · `packages/harness-bridge/src/contract.ts:296` · type · ×0 files · ×0 uses

```ts
export type SearchMatch
```

<a id="interface-SendOnceResult"></a>

**`SendOnceResult`** · `packages/harness-bridge/src/contract.ts:389` · type · ×0 files · ×0 uses

```ts
export type SendOnceResult
```

`turn`: the one the first `sendOnce` with the key started. `isRepeat`: this call added and started nothing.

<a id="interface-SessionActivity"></a>

**`SessionActivity`** · `packages/harness-bridge/src/contract.ts:347-359` · type · ×0 files · ×0 uses

```ts
export type SessionActivity
```

What a running session does right now; `since` is when it began.

<a id="interface-StepDecision"></a>

**`StepDecision`** · `packages/harness-bridge/src/contract.ts:651-659` · type · ×0 files · ×0 uses

```ts
export type StepDecision
```

<a id="interface-TokenCount"></a>

**`TokenCount`** · `packages/harness-bridge/src/contract.ts:413` · type · ×0 files · ×0 uses

```ts
export type TokenCount
```

<a id="interface-ToolCallRequest"></a>

**`ToolCallRequest`** · `packages/harness-bridge/src/contract.ts:604-617` · type · ×0 files · ×0 uses

```ts
export type ToolCallRequest
```

A tool call waiting for the decision of `RunHooks.beforeTool`; ids and `name` as in its `tool_call` item.

<a id="interface-ToolDecision"></a>

**`ToolDecision`** · `packages/harness-bridge/src/contract.ts:618-625` · type · ×0 files · ×0 uses

```ts
export type ToolDecision
```

<a id="interface-TranscriptItem"></a>

**`TranscriptItem`** · `packages/harness-bridge/src/contract.ts:475-529` · type · ×0 files · ×0 uses

```ts
export type TranscriptItem
```

<a id="interface-TurnUsage"></a>

**`TurnUsage`** · `packages/harness-bridge/src/contract.ts:300-306` · type · ×0 files · ×0 uses

```ts
export type TurnUsage
```

<a id="interface-UnappliedDefinitionField"></a>

**`UnappliedDefinitionField`** · `packages/harness-bridge/src/contract.ts:87-91` · type · ×0 files · ×0 uses

```ts
export type UnappliedDefinitionField
```

A top-level field of an agent definition that a harness cannot apply.

<a id="interface-UserContent"></a>

**`UserContent`** · `packages/harness-bridge/src/contract.ts:298` · type · ×0 files · ×0 uses

```ts
export type UserContent
```
