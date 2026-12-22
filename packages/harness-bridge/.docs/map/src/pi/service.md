# `src/pi/service`

The detached Pi service process: sessions, Pi process lifecycle, durable event log and one module per operation group.

One service per stateDir answers clients over a unix socket (protocol.ts) and owns every write to session files through a per-session writer lock. Operation groups (commands, dialogs, contextUsage, injectedContext, modelSwitch, setAgent, turnControl, lifecycle, marks, search, checkpoints, fork, sessionDeletion, usageMeters, structuredOutput, toolHooks ...) are listed in sessionMethods.ts; each registers its service methods and declares the capabilities `pi-bare` has because of it, and sessions.ts holds the state they share and tells them when a session is deleted, so each drops what it keeps for it in memory. Notable groups: marks (archive and pin, stored in stateDir, never in session files), usageMeters (`pi-bare` has no meters and answers an empty list), structuredOutput (no method of its own: turn control appends the schema to the prompt, and the turn's result is read back from the session file), fork (writes a new session file of Pi's own fork shape beside the source, cut at a turn's end), sessionDeletion (interrupts the running turn, then removes the session file and everything the service keeps for the session, `session.deleted` last), checkpoints (one per ended turn of the active branch; rewind and removeTurn move the leaf of Pi's session tree inside the session's Pi process and append a rewind record, conversation only, since `pi-bare` restores no files) and toolHooks (a gated session's tool gate stored in stateDir and the tool calls its Pi processes wait on until a client decides them; a session's deletion removes its gate and waiting calls).

## Parent

- [`src/pi/`](../pi.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`checkpoints.ts`](service/checkpoints.ts.md)           | Operation group of checkpoints, rewind and removeTurn: checkpoints come from the file, rewinds move the leaf in Pi. |
| [`commands.ts`](service/commands.ts.md)                 | Lists a session's harness commands from Pi's `get_commands` and runs them, extension commands at once. |
| [`contextEdits.ts`](service/contextEdits.ts.md)         | Declares the contextFold and contextPrune capabilities; registers no method. |
| [`contextUsage.ts`](service/contextUsage.ts.md)         | Operation group of contextUsage and contextBreakdown: used tokens from the conversation, window from Pi's model list. |
| [`dialogs.ts`](service/dialogs.ts.md)                   | Turns Pi's extension_ui_request events into dialogs, status items and notices, and sends the answers back. |
| [`eventLog.ts`](service/eventLog.ts.md)                 | The Pi service's durable per-session and all-sessions event log with cursors and subscriptions. |
| [`fork.ts`](service/fork.ts.md)                         | Operation group of `fork`: writes a session's fork as a new Pi session file cut at a turn's end and announces it. |
| [`images.ts`](service/images.ts.md)                     | Operation group answering image(ImageId) from the session's conversation. |
| [`injectedContext.ts`](service/injectedContext.ts.md)   | Injects context into a running or idle session as a custom message through the engine's extension command. |
| [`lifecycle.ts`](service/lifecycle.ts.md)               | Closes idle Pi processes of the Pi service and recovers from a crashed Pi process or a crashed service |
| [`liveSession.ts`](service/liveSession.ts.md)           | One session's running Pi process in the service: its kept conversation, active turn and live Pi events. |
| [`main.ts`](service/main.ts.md)                         | Entry of the detached Pi service process, started by client.ts with the ServiceLaunch as JSON argv. |
| [`marks.ts`](service/marks.ts.md)                       | Operation group for archive and pin: stores the mark in stateDir and announces the session. |
| [`modelSwitch.ts`](service/modelSwitch.ts.md)           | Changes a session's model and thinking level, through Pi when it runs, else by appending to the session file. |
| [`models.ts`](service/models.ts.md)                     | Lists the models Pi offers, with thinking levels derived per model, by asking a short-lived Pi process. |
| [`outsideWriters.ts`](service/outsideWriters.ts.md)     | Linux /proc heuristic deciding whether a Pi process outside the service holds a session (the open_elsewhere refusal). |
| [`paths.ts`](service/paths.ts.md)                       | Pure path rules of a Pi service's state dir and unix socket, and the path-inside-directory check. |
| [`protocol.ts`](service/protocol.ts.md)                 | Wire format between client and service: one JSON frame per line, core method names, protocol version. |
| [`runUsage.ts`](service/runUsage.ts.md)                 | Long-poll operation group giving a running turn's live token usage to the client's onUsage hook. |
| [`search.ts`](service/search.ts.md)                     | Operation group of session search: first matching user or assistant text per session, newest first, no index. |
| [`server.ts`](service/server.ts.md)                     | The long-lived service: unix-socket server with core methods, event-log subscriptions and the per-session writer locks. |
| [`sessionDeletion.ts`](service/sessionDeletion.ts.md)   | Operation group of `deleteSession` (capability `delete`): the only operation that removes a Pi session file. |
| [`sessionMethods.ts`](service/sessionMethods.ts.md)     | Registers the session methods and lists every operation group of the Pi service. |
| [`sessions.ts`](service/sessions.ts.md)                 | The Pi service's session state: create, list, transcript, turn start, removal and the hooks operation groups build on. |
| [`setAgent.ts`](service/setAgent.ts.md)                 | Operation group of setAgent: stores a session's new setup and closes its idle Pi process so the next turn loads it |
| [`structuredOutput.ts`](service/structuredOutput.ts.md) | Empty operation group that only declares the structuredOutput capability; the work is done elsewhere. |
| [`toolHooks.ts`](service/toolHooks.ts.md)               | Service group for beforeTool: stores a session's tool gate and holds the tool calls Pi waits on until a client decides. |
| [`turnControl.ts`](service/turnControl.ts.md)           | Pi service's turn control: send with delivery modes, interrupt, pending messages and the engine-held follow-up queue. |
| [`usageMeters.ts`](service/usageMeters.ts.md)           | Operation group of usage meters: pi-bare has none, so it answers an empty list. |
| [`writerLock.ts`](service/writerLock.ts.md)             | Per-session in-service queue that serialises every write to a session file and checks for an outside Pi holding it. |

## Entry points

- [`src/pi/service/main.ts`](service/main.ts.md) — bun src/pi/service/main.ts '<ServiceLaunch JSON>'

## Imports from

- [`src/`](../../src.md)
- [`src/pi/`](../pi.md)

## Imported by

- [`src/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineSplitter`](service/protocol.ts.md#interface-LineSplitter) | class | ×2 | ×2 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `src/pi/service/protocol.ts:115-123` |
| [`isInside`](service/paths.ts.md#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `src/pi/service/paths.ts:45-49` |
| [`ArchiveInput`](service/marks.ts.md#interface-ArchiveInput) | type | ×1 | ×1 |  | `src/pi/service/marks.ts:18` |
| [`CHECKPOINT_METHODS`](service/checkpoints.ts.md#interface-CHECKPOINT_METHODS) | constant | ×1 | ×3 | The service methods of the `Engine` operations of the same name. | `src/pi/service/checkpoints.ts:36-40` |
| [`COMMAND_METHODS`](service/commands.ts.md#interface-COMMAND_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`. | `src/pi/service/commands.ts:25-28` |
| [`CONTEXT_USAGE_METHODS`](service/contextUsage.ts.md#interface-CONTEXT_USAGE_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; input `{ id }`. | `src/pi/service/contextUsage.ts:34-37` |
| [`CORE_METHODS`](service/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×3 |  | `src/pi/service/protocol.ts:26-33` |
| [`CheckpointsInput`](service/checkpoints.ts.md#interface-CheckpointsInput) | type | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:42` |
| [`ClientFrame`](service/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `src/pi/service/protocol.ts:61-64` |
| [`CreateSessionInput`](service/sessions.ts.md#interface-CreateSessionInput) | type | ×1 | ×1 |  | `src/pi/service/sessions.ts:86-95` |
| [`DIALOG_METHODS`](service/dialogs.ts.md#interface-DIALOG_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. | `src/pi/service/dialogs.ts:42-45` |
| [`DecideInput`](service/toolHooks.ts.md#interface-DecideInput) | type | ×1 | ×1 |  | `src/pi/service/toolHooks.ts:63` |
| [`DeleteSessionInput`](service/sessionDeletion.ts.md#interface-DeleteSessionInput) | type | ×1 | ×1 |  | `src/pi/service/sessionDeletion.ts:24` |
| [`EventScope`](service/eventLog.ts.md#interface-EventScope) | type | ×1 | ×3 |  | `src/pi/service/eventLog.ts:33` |
| [`FORK_METHODS`](service/fork.ts.md#interface-FORK_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/fork.ts:30-32` |
| [`ForkInput`](service/fork.ts.md#interface-ForkInput) | type | ×1 | ×1 | Without `checkpoint` the fork is of the whole session. | `src/pi/service/fork.ts:35` |
| [`IMAGE_METHODS`](service/images.ts.md#interface-IMAGE_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`). | `src/pi/service/images.ts:14-16` |
| [`INJECTED_CONTEXT_METHODS`](service/injectedContext.ts.md#interface-INJECTED_CONTEXT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. | `src/pi/service/injectedContext.ts:43-45` |
| [`IsGatedInput`](service/toolHooks.ts.md#interface-IsGatedInput) | type | ×1 | ×1 |  | `src/pi/service/toolHooks.ts:55` |
| [`ListOptions`](service/sessions.ts.md#interface-ListOptions) | type | ×1 | ×1 |  | `src/pi/service/sessions.ts:97` |
| [`MARK_METHODS`](service/marks.ts.md#interface-MARK_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name. | `src/pi/service/marks.ts:13-16` |
| [`MODEL_SWITCH_METHODS`](service/modelSwitch.ts.md#interface-MODEL_SWITCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. | `src/pi/service/modelSwitch.ts:28-30` |
| [`NextCall`](service/toolHooks.ts.md#interface-NextCall) | type | ×1 | ×1 | A call waiting for its decision; `null` when none came within the long poll. | `src/pi/service/toolHooks.ts:61` |
| [`NextCallInput`](service/toolHooks.ts.md#interface-NextCallInput) | type | ×1 | ×1 | `deciding`: the request ids of the calls the caller is deciding now, which it is not offered again. | `src/pi/service/toolHooks.ts:58` |
| [`PI_BARE_CAPABILITIES`](service/sessionMethods.ts.md#interface-PI_BARE_CAPABILITIES) | constant | ×1 | ×1 | The capabilities of `pi-bare` as the built-in operation groups declare them. | `src/pi/service/sessionMethods.ts:81` |
| [`PROTOCOL_VERSION`](service/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape or to the core methods; a new method needs no raise. | `src/pi/service/protocol.ts:24` |
| [`PinInput`](service/marks.ts.md#interface-PinInput) | type | ×1 | ×1 |  | `src/pi/service/marks.ts:20` |
| [`RUN_USAGE_METHODS`](service/runUsage.ts.md#interface-RUN_USAGE_METHODS) | constant | ×1 | ×1 |  | `src/pi/service/runUsage.ts:33` |
| [`RemoveTurnInput`](service/checkpoints.ts.md#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:46` |
| [`RewindInput`](service/checkpoints.ts.md#interface-RewindInput) | type | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:44` |
| [`RunUsagePoll`](service/runUsage.ts.md#interface-RunUsagePoll) | type | ×1 | ×1 |  | `src/pi/service/runUsage.ts:41-46` |
| [`RunUsageQuery`](service/runUsage.ts.md#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `src/pi/service/runUsage.ts:36` |
| [`RunUsageReport`](service/runUsage.ts.md#interface-RunUsageReport) | type | ×1 | ×1 | The latest usage update of a session's turns. | `src/pi/service/runUsage.ts:39` |
| [`SEARCH_METHODS`](service/search.ts.md#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/search.ts:26-28` |
| [`SESSION_DELETION_METHODS`](service/sessionDeletion.ts.md#interface-SESSION_DELETION_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/sessionDeletion.ts:20-22` |
| [`SESSION_METHODS`](service/protocol.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×5 | The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name. | `src/pi/service/protocol.ts:36-42` |
| [`SET_AGENT_METHODS`](service/setAgent.ts.md#interface-SET_AGENT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, agent }`. | `src/pi/service/setAgent.ts:20-22` |
| [`SearchInput`](service/search.ts.md#interface-SearchInput) | type | ×1 | ×1 |  | `src/pi/service/search.ts:30` |
| [`SendInput`](service/turnControl.ts.md#interface-SendInput) | type | ×1 | ×1 |  | `src/pi/service/turnControl.ts:48-54` |
| [`ServiceFrame`](service/protocol.ts.md#interface-ServiceFrame) | type | ×1 | ×2 |  | `src/pi/service/protocol.ts:66-69` |
| [`ServiceInfo`](service/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×4 |  | `src/pi/service/protocol.ts:44-50` |
| [`ServiceLaunch`](service/server.ts.md#interface-ServiceLaunch) | type | ×1 | ×4 | How a client starts a service: its settings plus what tests add. | `src/pi/service/server.ts:45-53` |
| [`TOOL_HOOK_METHODS`](service/toolHooks.ts.md#interface-TOOL_HOOK_METHODS) | constant | ×1 | ×3 | The service methods `runHooks.ts` calls for `beforeTool`. | `src/pi/service/toolHooks.ts:49-53` |
| [`TURN_CONTROL_METHODS`](service/turnControl.ts.md#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×4 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `src/pi/service/turnControl.ts:39-44` |
| [`USAGE_METER_METHODS`](service/usageMeters.ts.md#interface-USAGE_METER_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/usageMeters.ts:12-14` |
| [`UsageInput`](service/usageMeters.ts.md#interface-UsageInput) | type | ×1 | ×1 |  | `src/pi/service/usageMeters.ts:16` |
| [`WireHarness`](service/sessionMethods.ts.md#interface-WireHarness) | type | ×1 | ×1 | A harness as it crosses the wire: its capabilities as an array. | `src/pi/service/sessionMethods.ts:84` |
| [`decodeEngineError`](service/protocol.ts.md#interface-decodeEngineError) | function | ×1 | ×1 |  | `src/pi/service/protocol.ts:108-112` |
| [`decodeFrameOrNull`](service/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `src/pi/service/protocol.ts:78-84` |
| [`defaultStateDir`](service/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `src/pi/service/paths.ts:29-31` |
| [`encodeFrame`](service/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `src/pi/service/protocol.ts:73-75` |
| [`loadExtraModules`](service/sessionMethods.ts.md#interface-loadExtraModules) | function | ×1 | ×1 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `src/pi/service/sessionMethods.ts:96-105` |
| [`servedMethods`](service/sessionMethods.ts.md#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `src/pi/service/sessionMethods.ts:90-93` |
| [`servicePaths`](service/paths.ts.md#interface-servicePaths) | function | ×1 | ×3 |  | `src/pi/service/paths.ts:33-42` |

**`LineSplitter`** · `src/pi/service/protocol.ts:115-123` · class · ×2 files · ×2 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.

**`isInside`** · `src/pi/service/paths.ts:45-49` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

**`ArchiveInput`** · `src/pi/service/marks.ts:18` · type · ×1 files · ×1 uses

```ts
export type ArchiveInput
```

**`CHECKPOINT_METHODS`** · `src/pi/service/checkpoints.ts:36-40` · constant · ×1 files · ×3 uses

```ts
export const CHECKPOINT_METHODS
```

The service methods of the `Engine` operations of the same name.

**`COMMAND_METHODS`** · `src/pi/service/commands.ts:25-28` · constant · ×1 files · ×2 uses

```ts
export const COMMAND_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`.

**`CONTEXT_USAGE_METHODS`** · `src/pi/service/contextUsage.ts:34-37` · constant · ×1 files · ×2 uses

```ts
export const CONTEXT_USAGE_METHODS
```

The service methods of the `Engine` operations of the same name; input `{ id }`.

**`CORE_METHODS`** · `src/pi/service/protocol.ts:26-33` · constant · ×1 files · ×3 uses

```ts
export const CORE_METHODS
```

**`CheckpointsInput`** · `src/pi/service/checkpoints.ts:42` · type · ×1 files · ×1 uses

```ts
export type CheckpointsInput
```

**`ClientFrame`** · `src/pi/service/protocol.ts:61-64` · type · ×1 files · ×1 uses

```ts
export type ClientFrame
```

**`CreateSessionInput`** · `src/pi/service/sessions.ts:86-95` · type · ×1 files · ×1 uses

```ts
export type CreateSessionInput
```

**`DIALOG_METHODS`** · `src/pi/service/dialogs.ts:42-45` · constant · ×1 files · ×2 uses

```ts
export const DIALOG_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`.

**`DecideInput`** · `src/pi/service/toolHooks.ts:63` · type · ×1 files · ×1 uses

```ts
export type DecideInput
```

**`DeleteSessionInput`** · `src/pi/service/sessionDeletion.ts:24` · type · ×1 files · ×1 uses

```ts
export type DeleteSessionInput
```

**`EventScope`** · `src/pi/service/eventLog.ts:33` · type · ×1 files · ×3 uses

```ts
export type EventScope
```

**`FORK_METHODS`** · `src/pi/service/fork.ts:30-32` · constant · ×1 files · ×1 uses

```ts
export const FORK_METHODS
```

The service method of the `Engine` operation of the same name.

**`ForkInput`** · `src/pi/service/fork.ts:35` · type · ×1 files · ×1 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

**`IMAGE_METHODS`** · `src/pi/service/images.ts:14-16` · constant · ×1 files · ×1 uses

```ts
export const IMAGE_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`).

**`INJECTED_CONTEXT_METHODS`** · `src/pi/service/injectedContext.ts:43-45` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`.

**`IsGatedInput`** · `src/pi/service/toolHooks.ts:55` · type · ×1 files · ×1 uses

```ts
export type IsGatedInput
```

**`ListOptions`** · `src/pi/service/sessions.ts:97` · type · ×1 files · ×1 uses

```ts
export type ListOptions
```

**`MARK_METHODS`** · `src/pi/service/marks.ts:13-16` · constant · ×1 files · ×2 uses

```ts
export const MARK_METHODS
```

The service methods of the `Engine` operations of the same name.

**`MODEL_SWITCH_METHODS`** · `src/pi/service/modelSwitch.ts:28-30` · constant · ×1 files · ×1 uses

```ts
export const MODEL_SWITCH_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`.

**`NextCall`** · `src/pi/service/toolHooks.ts:61` · type · ×1 files · ×1 uses

```ts
export type NextCall
```

A call waiting for its decision; `null` when none came within the long poll.

**`NextCallInput`** · `src/pi/service/toolHooks.ts:58` · type · ×1 files · ×1 uses

```ts
export type NextCallInput
```

`deciding`: the request ids of the calls the caller is deciding now, which it is not offered again.

**`PI_BARE_CAPABILITIES`** · `src/pi/service/sessionMethods.ts:81` · constant · ×1 files · ×1 uses

```ts
export const PI_BARE_CAPABILITIES: readonly Capability[]
```

The capabilities of `pi-bare` as the built-in operation groups declare them.

**`PROTOCOL_VERSION`** · `src/pi/service/protocol.ts:24` · constant · ×1 files · ×1 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape or to the core methods; a new method needs no raise.

**`PinInput`** · `src/pi/service/marks.ts:20` · type · ×1 files · ×1 uses

```ts
export type PinInput
```

**`RUN_USAGE_METHODS`** · `src/pi/service/runUsage.ts:33` · constant · ×1 files · ×1 uses

```ts
export const RUN_USAGE_METHODS
```

**`RemoveTurnInput`** · `src/pi/service/checkpoints.ts:46` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

**`RewindInput`** · `src/pi/service/checkpoints.ts:44` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

**`RunUsagePoll`** · `src/pi/service/runUsage.ts:41-46` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

**`RunUsageQuery`** · `src/pi/service/runUsage.ts:36` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

**`RunUsageReport`** · `src/pi/service/runUsage.ts:39` · type · ×1 files · ×1 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

**`SEARCH_METHODS`** · `src/pi/service/search.ts:26-28` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

**`SESSION_DELETION_METHODS`** · `src/pi/service/sessionDeletion.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SESSION_DELETION_METHODS
```

The service method of the `Engine` operation of the same name.

**`SESSION_METHODS`** · `src/pi/service/protocol.ts:36-42` · constant · ×1 files · ×5 uses

```ts
export const SESSION_METHODS
```

The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name.

**`SET_AGENT_METHODS`** · `src/pi/service/setAgent.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SET_AGENT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, agent }`.

**`SearchInput`** · `src/pi/service/search.ts:30` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

**`SendInput`** · `src/pi/service/turnControl.ts:48-54` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

**`ServiceFrame`** · `src/pi/service/protocol.ts:66-69` · type · ×1 files · ×2 uses

```ts
export type ServiceFrame
```

**`ServiceInfo`** · `src/pi/service/protocol.ts:44-50` · type · ×1 files · ×4 uses

```ts
export type ServiceInfo
```

**`ServiceLaunch`** · `src/pi/service/server.ts:45-53` · type · ×1 files · ×4 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

**`TOOL_HOOK_METHODS`** · `src/pi/service/toolHooks.ts:49-53` · constant · ×1 files · ×3 uses

```ts
export const TOOL_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `beforeTool`.

**`TURN_CONTROL_METHODS`** · `src/pi/service/turnControl.ts:39-44` · constant · ×1 files · ×4 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

**`USAGE_METER_METHODS`** · `src/pi/service/usageMeters.ts:12-14` · constant · ×1 files · ×1 uses

```ts
export const USAGE_METER_METHODS
```

The service method of the `Engine` operation of the same name.

**`UsageInput`** · `src/pi/service/usageMeters.ts:16` · type · ×1 files · ×1 uses

```ts
export type UsageInput
```

**`WireHarness`** · `src/pi/service/sessionMethods.ts:84` · type · ×1 files · ×1 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.

**`decodeEngineError`** · `src/pi/service/protocol.ts:108-112` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

**`decodeFrameOrNull`** · `src/pi/service/protocol.ts:78-84` · function · ×1 files · ×1 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`defaultStateDir`** · `src/pi/service/paths.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.

**`encodeFrame`** · `src/pi/service/protocol.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`loadExtraModules`** · `src/pi/service/sessionMethods.ts:96-105` · function · ×1 files · ×1 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

**`servedMethods`** · `src/pi/service/sessionMethods.ts:90-93` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

**`servicePaths`** · `src/pi/service/paths.ts:33-42` · function · ×1 files · ×3 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
