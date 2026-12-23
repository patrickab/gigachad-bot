# `packages/harness-bridge/src/pi/service`

?

## Parent

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`checkpoints.ts`](service/checkpoints.ts.md)           | Operation group of `checkpoints`, `rewind` and `removeTurn` (capability `checkpoints`, contract `pi-session-tree`). |
| [`commands.ts`](service/commands.ts.md)                 | Operation group of commands: the session's harness commands (Pi's extension commands, prompt templates and skills) and… |
| [`contextEdits.ts`](service/contextEdits.ts.md)         | Operation group of context folds and prunes (capabilities `contextFold`, `contextPrune`): pi-context-prune's fold and… |
| [`contextUsage.ts`](service/contextUsage.ts.md)         | Operation group of context usage: `contextUsage` and `contextBreakdown` of a session (capability `contextUsage`). |
| [`dialogs.ts`](service/dialogs.ts.md)                   | Operation group of Pi's extension UI: the dialogs an extension asks as `DialogRequest`s and their answers (capability… |
| [`eventLog.ts`](service/eventLog.ts.md)                 | The Pi service's durable event log: every `EngineEvent` the service's session code appends, readable by scope from a… |
| [`fork.ts`](service/fork.ts.md)                         | Operation group of `fork` (capability `fork`, contract `pi-session-tree`, "Fork"). |
| [`images.ts`](service/images.ts.md)                     | Operation group of images: `image` by its `ImageId`, and images in a sent message (capability `images`). |
| [`injectedContext.ts`](service/injectedContext.ts.md)   | Pi service operation group for injectContext: delivers an injection to a running or idle Pi session. |
| [`lifecycle.ts`](service/lifecycle.ts.md)               | Operation group of a session's Pi process lifecycle (contract `pi-engine`, "Durability"): closing idle Pi processes,… |
| [`liveSession.ts`](service/liveSession.ts.md)           | A session whose Pi process the service runs: the process, the session's parsed conversation kept while it lives, and… |
| [`main.ts`](service/main.ts.md)                         | Entry of the detached Pi service process: `bun main.ts '&lt;ServiceLaunch as JSON>'`, started by `client.ts`. Registers… |
| [`marks.ts`](service/marks.ts.md)                       | Operation group of `archive` and `pin` (capabilities `archive`, `pin`): setting and clearing a session's marks. |
| [`modelSwitch.ts`](service/modelSwitch.ts.md)           | Operation group of the model switch: `setModel`, a session's model and thinking level (capability `modelSwitch`). |
| [`models.ts`](service/models.ts.md)                     | Lists the models the Pi engine's one harness `pi-bare` offers, asked of a short-lived Pi in the user's agent dir. |
| [`moveSession.ts`](service/moveSession.ts.md)           | Operation group of `moveSession`: giving an idle session another workspace. No capability gates it. |
| [`outsideWriters.ts`](service/outsideWriters.ts.md)     | Which Pi process outside the service holds a session (contract `pi-open-elsewhere`): the decision behind the `conflict`… |
| [`paths.ts`](service/paths.ts.md)                       | Where a Pi service keeps its state inside its `stateDir`, and where its unix socket lies. |
| [`protocol.ts`](service/protocol.ts.md)                 | The wire between a Pi service and its clients: one JSON frame per line over the service's unix socket. |
| [`runUsage.ts`](service/runUsage.ts.md)                 | Operation group of a running turn's live usage, which the client's `onUsage` hook (`../runHooks.ts`) long-polls. No… |
| [`search.ts`](service/search.ts.md)                     | Operation group of `search` (capability `search`): finds the sessions whose conversation holds a query, newest session… |
| [`server.ts`](service/server.ts.md)                     | The Pi service: one long-lived process per `stateDir` that answers its clients over a unix socket and owns the durable… |
| [`sessionDeletion.ts`](service/sessionDeletion.ts.md)   | Operation group of `deleteSession` (capability `delete`): the one operation of the Pi engine that removes a session… |
| [`sessionFiles.ts`](service/sessionFiles.ts.md)         | The service's one cache of parsed session files: every read path that needs a stored session's entries reads here. |
| [`sessionMethods.ts`](service/sessionMethods.ts.md)     | The service module of the Pi engine's sessions and the registry of its operation groups. |
| [`sessions.ts`](service/sessions.ts.md)                 | The Pi service's sessions: what the session methods (`sessionMethods.ts`) answer, and the state every session operation… |
| [`setAgent.ts`](service/setAgent.ts.md)                 | Operation group of `setAgent`: replacing a session's stored setup (contract `engine-setup-and-injection`). No… |
| [`structuredOutput.ts`](service/structuredOutput.ts.md) | Operation group of structured output: `send` with an `outputSchema` (capability `structuredOutput`). |
| [`toolHooks.ts`](service/toolHooks.ts.md)               | Pi service operation group for beforeTool: stores gated sessions and holds the tool calls their Pi processes wait on. |
| [`turnControl.ts`](service/turnControl.ts.md)           | The Pi service's turn control: `send` with every delivery, `awaitTurn`, `interrupt`, `pendingMessages` and the… |
| [`usageMeters.ts`](service/usageMeters.ts.md)           | Operation group of `usage`, a harness's usage meters (capability `usage`). |
| [`writerLock.ts`](service/writerLock.ts.md)             | The per-session writer lock of the Pi service: every write to a session file (Pi's own turns and the engine's… |

## Imports from

- [`packages/harness-bridge/src/`](../../src.md)
- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineSplitter`](service/protocol.ts.md#interface-LineSplitter) | class | ×2 | ×2 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/service/protocol.ts:115-123` |
| [`isInside`](service/paths.ts.md#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/service/paths.ts:45-49` |
| [`ArchiveInput`](service/marks.ts.md#interface-ArchiveInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:18` |
| [`CHECKPOINT_METHODS`](service/checkpoints.ts.md#interface-CHECKPOINT_METHODS) | constant | ×1 | ×3 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/checkpoints.ts:35-39` |
| [`COMMAND_METHODS`](service/commands.ts.md#interface-COMMAND_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`. | `packages/harness-bridge/src/pi/service/commands.ts:25-28` |
| [`CONTEXT_USAGE_METHODS`](service/contextUsage.ts.md#interface-CONTEXT_USAGE_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; input `{ id }`. | `packages/harness-bridge/src/pi/service/contextUsage.ts:34-37` |
| [`CORE_METHODS`](service/protocol.ts.md#interface-CORE_METHODS) | constant | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/protocol.ts:26-33` |
| [`CheckpointsInput`](service/checkpoints.ts.md#interface-CheckpointsInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:41` |
| [`ClientFrame`](service/protocol.ts.md#interface-ClientFrame) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:61-64` |
| [`CreateSessionInput`](service/sessions.ts.md#interface-CreateSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessions.ts:88-97` |
| [`DIALOG_METHODS`](service/dialogs.ts.md#interface-DIALOG_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. | `packages/harness-bridge/src/pi/service/dialogs.ts:42-45` |
| [`DecideInput`](service/toolHooks.ts.md#interface-DecideInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/toolHooks.ts:64` |
| [`DeleteSessionInput`](service/sessionDeletion.ts.md#interface-DeleteSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:24` |
| [`EventScope`](service/eventLog.ts.md#interface-EventScope) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:33` |
| [`FORK_METHODS`](service/fork.ts.md#interface-FORK_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/fork.ts:30-32` |
| [`ForkInput`](service/fork.ts.md#interface-ForkInput) | type | ×1 | ×1 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/service/fork.ts:35` |
| [`IMAGE_METHODS`](service/images.ts.md#interface-IMAGE_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`). | `packages/harness-bridge/src/pi/service/images.ts:14-16` |
| [`INJECTED_CONTEXT_METHODS`](service/injectedContext.ts.md#interface-INJECTED_CONTEXT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`. | `packages/harness-bridge/src/pi/service/injectedContext.ts:43-45` |
| [`IsGatedInput`](service/toolHooks.ts.md#interface-IsGatedInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/toolHooks.ts:56` |
| [`ListOptions`](service/sessions.ts.md#interface-ListOptions) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessions.ts:99` |
| [`MARK_METHODS`](service/marks.ts.md#interface-MARK_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/marks.ts:13-16` |
| [`MODEL_SWITCH_METHODS`](service/modelSwitch.ts.md#interface-MODEL_SWITCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`. | `packages/harness-bridge/src/pi/service/modelSwitch.ts:27-29` |
| [`MOVE_SESSION_METHODS`](service/moveSession.ts.md#interface-MOVE_SESSION_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/moveSession.ts:21-23` |
| [`MoveSessionInput`](service/moveSession.ts.md#interface-MoveSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/moveSession.ts:25` |
| [`NextCall`](service/toolHooks.ts.md#interface-NextCall) | type | ×1 | ×1 | A call waiting for its decision; `null` when none came within the long poll. | `packages/harness-bridge/src/pi/service/toolHooks.ts:62` |
| [`NextCallInput`](service/toolHooks.ts.md#interface-NextCallInput) | type | ×1 | ×1 | `deciding`: the request ids of the calls the caller is deciding now, which it is not offered again. | `packages/harness-bridge/src/pi/service/toolHooks.ts:59` |
| [`PI_BARE_CAPABILITIES`](service/sessionMethods.ts.md#interface-PI_BARE_CAPABILITIES) | constant | ×1 | ×1 | The capabilities of `pi-bare` as the built-in operation groups declare them. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:83` |
| [`PROTOCOL_VERSION`](service/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×1 | ×1 | Raised with a change to an existing method's shape or to the core methods; a new method needs no raise. | `packages/harness-bridge/src/pi/service/protocol.ts:24` |
| [`PinInput`](service/marks.ts.md#interface-PinInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:20` |
| [`RUN_USAGE_METHODS`](service/runUsage.ts.md#interface-RUN_USAGE_METHODS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:33` |
| [`RemoveTurnInput`](service/checkpoints.ts.md#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:45` |
| [`RewindInput`](service/checkpoints.ts.md#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:43` |
| [`RunUsagePoll`](service/runUsage.ts.md#interface-RunUsagePoll) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/runUsage.ts:41-46` |
| [`RunUsageQuery`](service/runUsage.ts.md#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `packages/harness-bridge/src/pi/service/runUsage.ts:36` |
| [`RunUsageReport`](service/runUsage.ts.md#interface-RunUsageReport) | type | ×1 | ×1 | The latest usage update of a session's turns. | `packages/harness-bridge/src/pi/service/runUsage.ts:39` |
| [`SEARCH_METHODS`](service/search.ts.md#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/search.ts:27-29` |
| [`SESSION_DELETION_METHODS`](service/sessionDeletion.ts.md#interface-SESSION_DELETION_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:20-22` |
| [`SESSION_METHODS`](service/protocol.ts.md#interface-SESSION_METHODS) | constant | ×1 | ×5 | The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name. | `packages/harness-bridge/src/pi/service/protocol.ts:36-42` |
| [`SET_AGENT_METHODS`](service/setAgent.ts.md#interface-SET_AGENT_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id, agent }`. | `packages/harness-bridge/src/pi/service/setAgent.ts:20-22` |
| [`SearchInput`](service/search.ts.md#interface-SearchInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:31` |
| [`SendInput`](service/turnControl.ts.md#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/turnControl.ts:48-54` |
| [`ServiceFrame`](service/protocol.ts.md#interface-ServiceFrame) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/protocol.ts:66-69` |
| [`ServiceInfo`](service/protocol.ts.md#interface-ServiceInfo) | type | ×1 | ×4 |  | `packages/harness-bridge/src/pi/service/protocol.ts:44-50` |
| [`ServiceLaunch`](service/server.ts.md#interface-ServiceLaunch) | type | ×1 | ×4 | How a client starts a service: its settings plus what tests add. | `packages/harness-bridge/src/pi/service/server.ts:45-53` |
| [`ServicePaths`](service/paths.ts.md#interface-ServicePaths) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/paths.ts:17-26` |
| [`TOOL_HOOK_METHODS`](service/toolHooks.ts.md#interface-TOOL_HOOK_METHODS) | constant | ×1 | ×3 | The service methods `runHooks.ts` calls for `beforeTool`. | `packages/harness-bridge/src/pi/service/toolHooks.ts:50-54` |
| [`TURN_CONTROL_METHODS`](service/turnControl.ts.md#interface-TURN_CONTROL_METHODS) | constant | ×1 | ×4 | The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,… | `packages/harness-bridge/src/pi/service/turnControl.ts:39-44` |
| [`USAGE_METER_METHODS`](service/usageMeters.ts.md#interface-USAGE_METER_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/usageMeters.ts:12-14` |
| [`UsageInput`](service/usageMeters.ts.md#interface-UsageInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/usageMeters.ts:16` |
| [`WireHarness`](service/sessionMethods.ts.md#interface-WireHarness) | type | ×1 | ×1 | A harness as it crosses the wire: its capabilities as an array. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:86` |
| [`decodeEngineError`](service/protocol.ts.md#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:108-112` |
| [`decodeFrameOrNull`](service/protocol.ts.md#interface-decodeFrameOrNull) | function | ×1 | ×1 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/service/protocol.ts:78-84` |
| [`defaultStateDir`](service/paths.ts.md#interface-defaultStateDir) | function | ×1 | ×1 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/service/paths.ts:29-31` |
| [`encodeFrame`](service/protocol.ts.md#interface-encodeFrame) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/protocol.ts:73-75` |
| [`loadExtraModules`](service/sessionMethods.ts.md#interface-loadExtraModules) | function | ×1 | ×1 | Loads extra modules by absolute path: a default export function is a service module, an object an operation group. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:98-107` |
| [`servedMethods`](service/sessionMethods.ts.md#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/service/sessionMethods.ts:92-95` |
| [`servicePaths`](service/paths.ts.md#interface-servicePaths) | function | ×1 | ×3 |  | `packages/harness-bridge/src/pi/service/paths.ts:33-42` |

**`LineSplitter`** · `packages/harness-bridge/src/pi/service/protocol.ts:115-123` · class · ×2 files · ×2 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.

**`isInside`** · `packages/harness-bridge/src/pi/service/paths.ts:45-49` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

**`ArchiveInput`** · `packages/harness-bridge/src/pi/service/marks.ts:18` · type · ×1 files · ×1 uses

```ts
export type ArchiveInput
```

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:35-39` · constant · ×1 files · ×3 uses

```ts
export const CHECKPOINT_METHODS
```

The service methods of the `Engine` operations of the same name.

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/service/commands.ts:25-28` · constant · ×1 files · ×2 uses

```ts
export const COMMAND_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ id, name, args? }`.

**`CONTEXT_USAGE_METHODS`** · `packages/harness-bridge/src/pi/service/contextUsage.ts:34-37` · constant · ×1 files · ×2 uses

```ts
export const CONTEXT_USAGE_METHODS
```

The service methods of the `Engine` operations of the same name; input `{ id }`.

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/service/protocol.ts:26-33` · constant · ×1 files · ×3 uses

```ts
export const CORE_METHODS
```

**`CheckpointsInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:41` · type · ×1 files · ×1 uses

```ts
export type CheckpointsInput
```

**`ClientFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:61-64` · type · ×1 files · ×1 uses

```ts
export type ClientFrame
```

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/service/sessions.ts:88-97` · type · ×1 files · ×1 uses

```ts
export type CreateSessionInput
```

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/service/dialogs.ts:42-45` · constant · ×1 files · ×2 uses

```ts
export const DIALOG_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`.

**`DecideInput`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:64` · type · ×1 files · ×1 uses

```ts
export type DecideInput
```

**`DeleteSessionInput`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:24` · type · ×1 files · ×1 uses

```ts
export type DeleteSessionInput
```

**`EventScope`** · `packages/harness-bridge/src/pi/service/eventLog.ts:33` · type · ×1 files · ×3 uses

```ts
export type EventScope
```

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/service/fork.ts:30-32` · constant · ×1 files · ×1 uses

```ts
export const FORK_METHODS
```

The service method of the `Engine` operation of the same name.

**`ForkInput`** · `packages/harness-bridge/src/pi/service/fork.ts:35` · type · ×1 files · ×1 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/service/images.ts:14-16` · constant · ×1 files · ×1 uses

```ts
export const IMAGE_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`).

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/service/injectedContext.ts:43-45` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, ...InjectedContext }`.

**`IsGatedInput`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:56` · type · ×1 files · ×1 uses

```ts
export type IsGatedInput
```

**`ListOptions`** · `packages/harness-bridge/src/pi/service/sessions.ts:99` · type · ×1 files · ×1 uses

```ts
export type ListOptions
```

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/service/marks.ts:13-16` · constant · ×1 files · ×2 uses

```ts
export const MARK_METHODS
```

The service methods of the `Engine` operations of the same name.

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/service/modelSwitch.ts:27-29` · constant · ×1 files · ×1 uses

```ts
export const MODEL_SWITCH_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, model?, thinking? }`.

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/service/moveSession.ts:21-23` · constant · ×1 files · ×1 uses

```ts
export const MOVE_SESSION_METHODS
```

The service method of the `Engine` operation of the same name.

**`MoveSessionInput`** · `packages/harness-bridge/src/pi/service/moveSession.ts:25` · type · ×1 files · ×1 uses

```ts
export type MoveSessionInput
```

**`NextCall`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:62` · type · ×1 files · ×1 uses

```ts
export type NextCall
```

A call waiting for its decision; `null` when none came within the long poll.

**`NextCallInput`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:59` · type · ×1 files · ×1 uses

```ts
export type NextCallInput
```

`deciding`: the request ids of the calls the caller is deciding now, which it is not offered again.

**`PI_BARE_CAPABILITIES`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:83` · constant · ×1 files · ×1 uses

```ts
export const PI_BARE_CAPABILITIES: readonly Capability[]
```

The capabilities of `pi-bare` as the built-in operation groups declare them.

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/service/protocol.ts:24` · constant · ×1 files · ×1 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape or to the core methods; a new method needs no raise.

**`PinInput`** · `packages/harness-bridge/src/pi/service/marks.ts:20` · type · ×1 files · ×1 uses

```ts
export type PinInput
```

**`RUN_USAGE_METHODS`** · `packages/harness-bridge/src/pi/service/runUsage.ts:33` · constant · ×1 files · ×1 uses

```ts
export const RUN_USAGE_METHODS
```

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:45` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

**`RewindInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:43` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

**`RunUsagePoll`** · `packages/harness-bridge/src/pi/service/runUsage.ts:41-46` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

**`RunUsageQuery`** · `packages/harness-bridge/src/pi/service/runUsage.ts:36` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

**`RunUsageReport`** · `packages/harness-bridge/src/pi/service/runUsage.ts:39` · type · ×1 files · ×1 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/service/search.ts:27-29` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SESSION_DELETION_METHODS
```

The service method of the `Engine` operation of the same name.

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/service/protocol.ts:36-42` · constant · ×1 files · ×5 uses

```ts
export const SESSION_METHODS
```

The session methods (`sessionMethods.ts`); their inputs and outputs are the `Engine` operations' of the same name.

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/service/setAgent.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SET_AGENT_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id, agent }`.

**`SearchInput`** · `packages/harness-bridge/src/pi/service/search.ts:31` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

**`SendInput`** · `packages/harness-bridge/src/pi/service/turnControl.ts:48-54` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

**`ServiceFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:66-69` · type · ×1 files · ×2 uses

```ts
export type ServiceFrame
```

**`ServiceInfo`** · `packages/harness-bridge/src/pi/service/protocol.ts:44-50` · type · ×1 files · ×4 uses

```ts
export type ServiceInfo
```

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/service/server.ts:45-53` · type · ×1 files · ×4 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

**`ServicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:17-26` · type · ×1 files · ×1 uses

```ts
export type ServicePaths
```

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:50-54` · constant · ×1 files · ×3 uses

```ts
export const TOOL_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `beforeTool`.

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/service/turnControl.ts:39-44` · constant · ×1 files · ×4 uses

```ts
export const TURN_CONTROL_METHODS
```

The service methods of the `Engine` operations of the same name. `send` takes `{ id, text, images, delivery?,
outputSchema? }`: the message's text parts joined, its image parts as they are (the engine refuses what is not
supported first); `outputSchema` goes to Pi inside the prompt (`../structuredOutput.ts`).

**`USAGE_METER_METHODS`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:12-14` · constant · ×1 files · ×1 uses

```ts
export const USAGE_METER_METHODS
```

The service method of the `Engine` operation of the same name.

**`UsageInput`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:16` · type · ×1 files · ×1 uses

```ts
export type UsageInput
```

**`WireHarness`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:86` · type · ×1 files · ×1 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.

**`decodeEngineError`** · `packages/harness-bridge/src/pi/service/protocol.ts:108-112` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/service/protocol.ts:78-84` · function · ×1 files · ×1 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`defaultStateDir`** · `packages/harness-bridge/src/pi/service/paths.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.

**`encodeFrame`** · `packages/harness-bridge/src/pi/service/protocol.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`loadExtraModules`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:98-107` · function · ×1 files · ×1 uses

```ts
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules>
```

Loads extra modules by absolute path: a default export function is a service module, an object an operation group.

**`servedMethods`** · `packages/harness-bridge/src/pi/service/sessionMethods.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

**`servicePaths`** · `packages/harness-bridge/src/pi/service/paths.ts:33-42` · function · ×1 files · ×3 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```
