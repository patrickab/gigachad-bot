# `packages/harness-bridge/src/pi/wire`

What the Pi client and the background Pi service agree on: operations, message format, socket path and launch settings.

The client runs in every program that connects to Pi sessions, the service in a process of its own. Both read this directory and neither needs the other's code, so connecting stays cheap, and since calls and handlers take their types from one declaration, the compiler reports the side that was not adapted to a change.

A running service may be older or newer than the client. A client counts a service as older when its protocol version is lower or it lacks a method the client serves, and replaces it once it is idle; a busy one is used as it is. So a method name is never removed or renamed, or an older client would stop a newer service, and whatever an older service would silently ignore as an unknown field gets a method of its own, which it rejects as `outdated`. When a client asks for it, a fingerprint of the sources decides instead.

## Boundaries

- Imports nothing of `service/`: every connecting program loads this directory

## Where to change

- Add an operation, or change what one takes and answers: `packages/harness-bridge/src/pi/wire/operations.ts`
- Change the shape of an existing method, which needs a protocol version raise: `packages/harness-bridge/src/pi/wire/operations.ts`, `packages/harness-bridge/src/pi/wire/protocol.ts`

## Parent

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`operations.ts`](wire/operations.ts.md)               | Declares every method the Pi service answers, with its input, output and the abilities it gives. |
| [`paths.ts`](wire/paths.ts.md)                         | Where the Pi service keeps its files and where its socket lies. |
| [`protocol.ts`](wire/protocol.ts.md)                   | Defines the message format between the background Pi service and its clients: one JSON frame per line on a socket. |
| [`serviceLaunch.ts`](wire/serviceLaunch.ts.md)         | The settings a client passes to start a Pi service. |
| [`sourceFingerprint.ts`](wire/sourceFingerprint.ts.md) | Fingerprints the sources a Pi service runs, to tell a service from other sources apart. |

## Imported by

- [`packages/agent-factory/scripts/`](../../../agent-factory/scripts.md)
- [`packages/harness-bridge/src/pi/`](../pi.md)
- [`packages/harness-bridge/src/pi/service/`](service.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OPERATIONS`](wire/operations.ts.md#interface-OPERATIONS) | constant | ×27 | ×28 |  | `packages/harness-bridge/src/pi/wire/operations.ts:275-304` |
| [`LineSplitter`](wire/protocol.ts.md#interface-LineSplitter) | class | ×4 | ×4 | Splits a stream of text chunks into its lines, holding a partial last one until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:114-124` |
| [`SESSION_METHODS`](wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×4 | ×14 | What a service answers whatever its operation groups. | `packages/harness-bridge/src/pi/wire/operations.ts:73-81` |
| [`STEP_HOOK_METHODS`](wire/operations.ts.md#interface-STEP_HOOK_METHODS) | constant | ×4 | ×9 | `nextStep` is a long poll: `null` when no step came meanwhile. | `packages/harness-bridge/src/pi/wire/operations.ts:254-259` |
| [`ServiceMethod`](wire/protocol.ts.md#interface-ServiceMethod) | type | ×4 | ×12 | The name of a service method; its type carries the method's input and output, which no value holds. | `packages/harness-bridge/src/pi/wire/protocol.ts:19` |
| [`TURN_LEFT_WITHOUT_END`](wire/operations.ts.md#interface-TURN_LEFT_WITHOUT_END) | constant | ×4 | ×3 | The result of a turn without an end that no process runs any more. | `packages/harness-bridge/src/pi/wire/operations.ts:318-322` |
| [`ToolGate`](wire/operations.ts.md#interface-ToolGate) | type | ×4 | ×6 | What a session with a `beforeTool` hook is created with. | `packages/harness-bridge/src/pi/wire/operations.ts:55` |
| [`defaultSessionsDir`](wire/paths.ts.md#interface-defaultSessionsDir) | function | ×4 | ×5 |  | `packages/harness-bridge/src/pi/wire/paths.ts:26-28` |
| [`BTW_METHODS`](wire/operations.ts.md#interface-BTW_METHODS) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:235-237` |
| [`CORE_METHODS`](wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×3 | ×7 | Never change their shape: clients of any version replace an older service through them. | `packages/harness-bridge/src/pi/wire/protocol.ts:30-36` |
| [`ClientFrame`](wire/protocol.ts.md#interface-ClientFrame) | type | ×3 | ×5 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:59-62` |
| [`MODEL_REQUEST_METHODS`](wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:261-263` |
| [`NextAskInput`](wire/operations.ts.md#interface-NextAskInput) | type | ×3 | ×5 | `deciding`: the request ids of the asks the caller is deciding now, which it is not offered again. | `packages/harness-bridge/src/pi/wire/operations.ts:240` |
| [`RUN_USAGE_METHODS`](wire/operations.ts.md#interface-RUN_USAGE_METHODS) | constant | ×3 | ×3 | A long poll: answers at the next change, or unchanged after a while without one. | `packages/harness-bridge/src/pi/wire/operations.ts:185-187` |
| [`TOOL_HOOK_METHODS`](wire/operations.ts.md#interface-TOOL_HOOK_METHODS) | constant | ×3 | ×7 | `nextCall` is a long poll: `null` when no call came meanwhile. | `packages/harness-bridge/src/pi/wire/operations.ts:245-249` |
| [`TURN_CONTROL_METHODS`](wire/operations.ts.md#interface-TURN_CONTROL_METHODS) | constant | ×3 | ×15 |  | `packages/harness-bridge/src/pi/wire/operations.ts:95-103` |
| [`decodeFrameOrNull`](wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×3 | ×3 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:76-83` |
| [`encodeFrame`](wire/protocol.ts.md#interface-encodeFrame) | function | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:71-73` |
| [`servicePaths`](wire/paths.ts.md#interface-servicePaths) | function | ×3 | ×6 |  | `packages/harness-bridge/src/pi/wire/paths.ts:30-39` |
| [`CHECKPOINT_METHODS`](wire/operations.ts.md#interface-CHECKPOINT_METHODS) | constant | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/operations.ts:215-219` |
| [`COMMAND_METHODS`](wire/operations.ts.md#interface-COMMAND_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:118-121` |
| [`CONTEXT_USAGE_METHODS`](wire/operations.ts.md#interface-CONTEXT_USAGE_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:129-132` |
| [`CreateSessionInput`](wire/operations.ts.md#interface-CreateSessionInput) | type | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/operations.ts:57-68` |
| [`DIALOG_METHODS`](wire/operations.ts.md#interface-DIALOG_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:111-114` |
| [`EventScope`](wire/protocol.ts.md#interface-EventScope) | type | ×2 | ×13 | One session's events, or the all-scope events of every session. | `packages/harness-bridge/src/pi/wire/protocol.ts:14` |
| [`FORK_METHODS`](wire/operations.ts.md#interface-FORK_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:224-226` |
| [`IMAGE_METHODS`](wire/operations.ts.md#interface-IMAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:163-165` |
| [`INJECTED_CONTEXT_METHODS`](wire/operations.ts.md#interface-INJECTED_CONTEXT_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:134-137` |
| [`ListOptions`](wire/operations.ts.md#interface-ListOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:70` |
| [`MARK_METHODS`](wire/operations.ts.md#interface-MARK_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:189-192` |
| [`MODEL_SWITCH_METHODS`](wire/operations.ts.md#interface-MODEL_SWITCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:125-127` |
| [`MOVE_SESSION_METHODS`](wire/operations.ts.md#interface-MOVE_SESSION_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:158-161` |
| [`PROTOCOL_VERSION`](wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×2 | ×2 | Raised when the shape of a method or the events of a scope change; a new method needs no raise. | `packages/harness-bridge/src/pi/wire/protocol.ts:27` |
| [`RENAME_METHODS`](wire/operations.ts.md#interface-RENAME_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:201-203` |
| [`RESOURCE_USAGE_METHODS`](wire/operations.ts.md#interface-RESOURCE_USAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:265-267` |
| [`RunUsageReport`](wire/operations.ts.md#interface-RunUsageReport) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:175` |
| [`SEARCH_METHODS`](wire/operations.ts.md#interface-SEARCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:207-209` |
| [`SEND_ONCE_METHODS`](wire/operations.ts.md#interface-SEND_ONCE_METHODS) | constant | ×2 | ×4 | `key`: the caller's own id of the message, unique in the session. | `packages/harness-bridge/src/pi/wire/operations.ts:106-109` |
| [`SESSION_DELETION_METHODS`](wire/operations.ts.md#interface-SESSION_DELETION_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:228-231` |
| [`SET_AGENT_METHODS`](wire/operations.ts.md#interface-SET_AGENT_METHODS) | constant | ×2 | ×6 | The `WithConnectors` pair takes a definition with an MCP server that has `signIn` or `isOnDemand`. | `packages/harness-bridge/src/pi/wire/operations.ts:142-146` |
| [`ServiceFrame`](wire/protocol.ts.md#interface-ServiceFrame) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:64-67` |
| [`ServiceInfo`](wire/protocol.ts.md#interface-ServiceInfo) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:38-48` |
| [`ServiceLaunch`](wire/serviceLaunch.ts.md#interface-ServiceLaunch) | type | ×2 | ×5 | The settings plus what tests add. | `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:19-24` |
| [`ServicePaths`](wire/paths.ts.md#interface-ServicePaths) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/paths.ts:11-20` |
| [`ServiceSettings`](wire/serviceLaunch.ts.md#interface-ServiceSettings) | type | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:3-16` |
| [`SetAgentInput`](wire/operations.ts.md#interface-SetAgentInput) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:139` |
| [`StepAsk`](wire/operations.ts.md#interface-StepAsk) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:251` |
| [`TOOL_LIMIT_METHODS`](wire/operations.ts.md#interface-TOOL_LIMIT_METHODS) | constant | ×2 | ×8 | For a definition with a `toolLimit`; the `WithServerTools` pair for one with an MCP server that lists `tools`. | `packages/harness-bridge/src/pi/wire/operations.ts:149-154` |
| [`ToolCallAsk`](wire/operations.ts.md#interface-ToolCallAsk) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:242` |
| [`VISIBILITY_METHODS`](wire/operations.ts.md#interface-VISIBILITY_METHODS) | constant | ×2 | ×8 |  | `packages/harness-bridge/src/pi/wire/operations.ts:194-199` |
| [`defaultStateDir`](wire/paths.ts.md#interface-defaultStateDir) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/paths.ts:22-24` |
| [`isInside`](wire/paths.ts.md#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/wire/paths.ts:42-46` |
| [`piBareCapabilities`](wire/operations.ts.md#interface-piBareCapabilities) | function | ×2 | ×2 | What Pi's harness declares with the built-in groups and `extraGroups`. | `packages/harness-bridge/src/pi/wire/operations.ts:307-309` |
| [`readSourceFingerprint`](wire/sourceFingerprint.ts.md#interface-readSourceFingerprint) | function | ×2 | ×2 | Reads the sources anew at each call; throws when one cannot be read. | `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:11-20` |
| [`BtwInput`](wire/operations.ts.md#interface-BtwInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:233` |
| [`Delivery`](wire/operations.ts.md#interface-Delivery) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:88` |
| [`ForkInput`](wire/operations.ts.md#interface-ForkInput) | type | ×1 | ×3 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/wire/operations.ts:222` |
| [`LIFECYCLE_METHODS`](wire/operations.ts.md#interface-LIFECYCLE_METHODS) | constant | ×1 | ×1 | Closes the session's Pi process when no turn runs. | `packages/harness-bridge/src/pi/wire/operations.ts:168-170` |
| [`OperationDeclaration`](wire/operations.ts.md#interface-OperationDeclaration) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:269-273` |
| [`RemoveTurnInput`](wire/operations.ts.md#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:213` |
| [`RewindInput`](wire/operations.ts.md#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:211` |
| [`RunCommandInput`](wire/operations.ts.md#interface-RunCommandInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:116` |
| [`RunUsagePoll`](wire/operations.ts.md#interface-RunUsagePoll) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:177-182` |
| [`RunUsageQuery`](wire/operations.ts.md#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `packages/harness-bridge/src/pi/wire/operations.ts:173` |
| [`SearchInput`](wire/operations.ts.md#interface-SearchInput) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:205` |
| [`SendInput`](wire/operations.ts.md#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:90` |
| [`SessionInput`](wire/operations.ts.md#interface-SessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:46` |
| [`SessionPageInput`](wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | `cursor`: how many items to skip. | `packages/harness-bridge/src/pi/wire/operations.ts:49` |
| [`SetModelInput`](wire/operations.ts.md#interface-SetModelInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:123` |
| [`WireImage`](wire/operations.ts.md#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:83` |
| [`WireMessage`](wire/operations.ts.md#interface-WireMessage) | type | ×1 | ×1 | A message as it crosses the wire: its text parts joined, its image parts as they are. | `packages/harness-bridge/src/pi/wire/operations.ts:86` |
| [`decodeEngineError`](wire/protocol.ts.md#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:107-111` |
| [`encodeEngineError`](wire/protocol.ts.md#interface-encodeEngineError) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:102-105` |
| [`servedMethods`](wire/operations.ts.md#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/wire/operations.ts:312-315` |

**`OPERATIONS`** · `packages/harness-bridge/src/pi/wire/operations.ts:275-304` · constant · ×27 files · ×28 uses

```ts
export const OPERATIONS
```

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:114-124` · class · ×4 files · ×4 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into its lines, holding a partial last one until its end arrives.

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:73-81` · constant · ×4 files · ×14 uses

```ts
export const SESSION_METHODS
```

What a service answers whatever its operation groups.

**`STEP_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:254-259` · constant · ×4 files · ×9 uses

```ts
export const STEP_HOOK_METHODS
```

`nextStep` is a long poll: `null` when no step came meanwhile.

**`ServiceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:19` · type · ×4 files · ×12 uses

```ts
export type ServiceMethod<Input, Output>
```

The name of a service method; its type carries the method's input and output, which no value holds.

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/wire/operations.ts:318-322` · constant · ×4 files · ×3 uses

```ts
export const TURN_LEFT_WITHOUT_END: TurnResult
```

The result of a turn without an end that no process runs any more.

**`ToolGate`** · `packages/harness-bridge/src/pi/wire/operations.ts:55` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

What a session with a `beforeTool` hook is created with.

**`defaultSessionsDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:26-28` · function · ×4 files · ×5 uses

```ts
export function defaultSessionsDir(agentDir: string): string
```

**`BTW_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:235-237` · constant · ×3 files · ×3 uses

```ts
export const BTW_METHODS
```

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:30-36` · constant · ×3 files · ×7 uses

```ts
export const CORE_METHODS
```

Never change their shape: clients of any version replace an older service through them.

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:59-62` · type · ×3 files · ×5 uses

```ts
export type ClientFrame
```

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:261-263` · constant · ×3 files · ×3 uses

```ts
export const MODEL_REQUEST_METHODS
```

**`NextAskInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:240` · type · ×3 files · ×5 uses

```ts
export type NextAskInput
```

`deciding`: the request ids of the asks the caller is deciding now, which it is not offered again.

**`RUN_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:185-187` · constant · ×3 files · ×3 uses

```ts
export const RUN_USAGE_METHODS
```

A long poll: answers at the next change, or unchanged after a while without one.

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:245-249` · constant · ×3 files · ×7 uses

```ts
export const TOOL_HOOK_METHODS
```

`nextCall` is a long poll: `null` when no call came meanwhile.

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:95-103` · constant · ×3 files · ×15 uses

```ts
export const TURN_CONTROL_METHODS
```

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:76-83` · function · ×3 files · ×3 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:71-73` · function · ×3 files · ×3 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-39` · function · ×3 files · ×6 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:215-219` · constant · ×2 files · ×6 uses

```ts
export const CHECKPOINT_METHODS
```

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:118-121` · constant · ×2 files · ×4 uses

```ts
export const COMMAND_METHODS
```

**`CONTEXT_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:129-132` · constant · ×2 files · ×4 uses

```ts
export const CONTEXT_USAGE_METHODS
```

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:57-68` · type · ×2 files · ×6 uses

```ts
export type CreateSessionInput
```

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:111-114` · constant · ×2 files · ×4 uses

```ts
export const DIALOG_METHODS
```

**`EventScope`** · `packages/harness-bridge/src/pi/wire/protocol.ts:14` · type · ×2 files · ×13 uses

```ts
export type EventScope
```

One session's events, or the all-scope events of every session.

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:224-226` · constant · ×2 files · ×2 uses

```ts
export const FORK_METHODS
```

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:163-165` · constant · ×2 files · ×2 uses

```ts
export const IMAGE_METHODS
```

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:134-137` · constant · ×2 files · ×4 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

**`ListOptions`** · `packages/harness-bridge/src/pi/wire/operations.ts:70` · type · ×2 files · ×3 uses

```ts
export type ListOptions
```

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:189-192` · constant · ×2 files · ×4 uses

```ts
export const MARK_METHODS
```

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:125-127` · constant · ×2 files · ×2 uses

```ts
export const MODEL_SWITCH_METHODS
```

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:158-161` · constant · ×2 files · ×4 uses

```ts
export const MOVE_SESSION_METHODS
```

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:27` · constant · ×2 files · ×2 uses

```ts
export const PROTOCOL_VERSION
```

Raised when the shape of a method or the events of a scope change; a new method needs no raise.

**`RENAME_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:201-203` · constant · ×2 files · ×2 uses

```ts
export const RENAME_METHODS
```

**`RESOURCE_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:265-267` · constant · ×2 files · ×2 uses

```ts
export const RESOURCE_USAGE_METHODS
```

**`RunUsageReport`** · `packages/harness-bridge/src/pi/wire/operations.ts:175` · type · ×2 files · ×2 uses

```ts
export type RunUsageReport
```

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:207-209` · constant · ×2 files · ×2 uses

```ts
export const SEARCH_METHODS
```

**`SEND_ONCE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:106-109` · constant · ×2 files · ×4 uses

```ts
export const SEND_ONCE_METHODS
```

`key`: the caller's own id of the message, unique in the session.

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:228-231` · constant · ×2 files · ×4 uses

```ts
export const SESSION_DELETION_METHODS
```

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:142-146` · constant · ×2 files · ×6 uses

```ts
export const SET_AGENT_METHODS
```

The `WithConnectors` pair takes a definition with an MCP server that has `signIn` or `isOnDemand`.

**`ServiceFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:64-67` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:38-48` · type · ×2 files · ×4 uses

```ts
export type ServiceInfo
```

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:19-24` · type · ×2 files · ×5 uses

```ts
export type ServiceLaunch
```

The settings plus what tests add.

**`ServicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:11-20` · type · ×2 files · ×3 uses

```ts
export type ServicePaths
```

**`ServiceSettings`** · `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:3-16` · type · ×2 files · ×6 uses

```ts
export type ServiceSettings
```

**`SetAgentInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:139` · type · ×2 files · ×3 uses

```ts
export type SetAgentInput
```

**`StepAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:251` · type · ×2 files · ×4 uses

```ts
export type StepAsk
```

**`TOOL_LIMIT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:149-154` · constant · ×2 files · ×8 uses

```ts
export const TOOL_LIMIT_METHODS
```

For a definition with a `toolLimit`; the `WithServerTools` pair for one with an MCP server that lists `tools`.

**`ToolCallAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:242` · type · ×2 files · ×4 uses

```ts
export type ToolCallAsk
```

**`VISIBILITY_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:194-199` · constant · ×2 files · ×8 uses

```ts
export const VISIBILITY_METHODS
```

**`defaultStateDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:22-24` · function · ×2 files · ×2 uses

```ts
export function defaultStateDir(agentDir: string): string
```

**`isInside`** · `packages/harness-bridge/src/pi/wire/paths.ts:42-46` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

**`piBareCapabilities`** · `packages/harness-bridge/src/pi/wire/operations.ts:307-309` · function · ×2 files · ×2 uses

```ts
export function piBareCapabilities(extraGroups: readonly OperationDeclaration[] = []): Capability[]
```

What Pi's harness declares with the built-in groups and `extraGroups`.

**`readSourceFingerprint`** · `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:11-20` · function · ×2 files · ×2 uses

```ts
export function readSourceFingerprint(extraModules: readonly string[] = []): string
```

Reads the sources anew at each call; throws when one cannot be read.

**`BtwInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:233` · type · ×1 files · ×1 uses

```ts
export type BtwInput
```

**`Delivery`** · `packages/harness-bridge/src/pi/wire/operations.ts:88` · type · ×1 files · ×1 uses

```ts
export type Delivery
```

**`ForkInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:222` · type · ×1 files · ×3 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

**`LIFECYCLE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:168-170` · constant · ×1 files · ×1 uses

```ts
export const LIFECYCLE_METHODS
```

Closes the session's Pi process when no turn runs.

**`OperationDeclaration`** · `packages/harness-bridge/src/pi/wire/operations.ts:269-273` · type · ×1 files · ×1 uses

```ts
export type OperationDeclaration
```

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:213` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

**`RewindInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:211` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

**`RunCommandInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:116` · type · ×1 files · ×1 uses

```ts
export type RunCommandInput
```

**`RunUsagePoll`** · `packages/harness-bridge/src/pi/wire/operations.ts:177-182` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

**`RunUsageQuery`** · `packages/harness-bridge/src/pi/wire/operations.ts:173` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

**`SearchInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:205` · type · ×1 files · ×3 uses

```ts
export type SearchInput
```

**`SendInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:90` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

**`SessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:46` · type · ×1 files · ×1 uses

```ts
export type SessionInput
```

**`SessionPageInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:49` · type · ×1 files · ×2 uses

```ts
export type SessionPageInput
```

`cursor`: how many items to skip.

**`SetModelInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:123` · type · ×1 files · ×1 uses

```ts
export type SetModelInput
```

**`WireImage`** · `packages/harness-bridge/src/pi/wire/operations.ts:83` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

**`WireMessage`** · `packages/harness-bridge/src/pi/wire/operations.ts:86` · type · ×1 files · ×1 uses

```ts
export type WireMessage
```

A message as it crosses the wire: its text parts joined, its image parts as they are.

**`decodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:107-111` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

**`encodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:102-105` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

**`servedMethods`** · `packages/harness-bridge/src/pi/wire/operations.ts:312-315` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationDeclaration[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.
