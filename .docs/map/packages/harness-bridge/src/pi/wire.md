# `packages/harness-bridge/src/pi/wire`

What the Pi client and the background Pi service agree on: operations, message format, socket path and launch settings.

The client runs in every program that connects to Pi sessions, the service in a process of its own. Both read this directory and neither needs the other's code, so connecting stays cheap. The client's calls and the service's handlers take their types from the same declaration, so the compiler reports the side that was not adapted to a change.
The client starts the service with the launch settings and finds its socket by the state directory's path. It then sends calls and event subscriptions as lines of JSON. By the protocol version and the served methods, or by the fingerprint of the sources when asked to, it decides whether a running service is outdated.

## Boundaries

- Imports nothing of `service/` and nothing that loads a schema validator
- The client files, the service and the session index import from here

## Where to change

- Add an operation, or change what one takes and answers: `packages/harness-bridge/src/pi/wire/operations.ts`
- Change the shape of an existing method, which needs a protocol version raise: `packages/harness-bridge/src/pi/wire/operations.ts`, `packages/harness-bridge/src/pi/wire/protocol.ts`

## Parent

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`operations.ts`](wire/operations.ts.md)               | The operations a Pi service answers, declared once for both sides: per operation group its service methods, each with… |
| [`paths.ts`](wire/paths.ts.md)                         | Where a Pi service keeps its state inside its `stateDir`, and where its unix socket lies. |
| [`protocol.ts`](wire/protocol.ts.md)                   | Defines the message format between the background Pi service and its clients: one JSON frame per line on a socket. |
| [`serviceLaunch.ts`](wire/serviceLaunch.ts.md)         | How a client starts a Pi service: the JSON argument `client.ts` passes to `service/main.ts`. Types only. Resolved paths… |
| [`sourceFingerprint.ts`](wire/sourceFingerprint.ts.md) | The fingerprint of the sources a Pi service runs: `service/main.ts` takes it at the service's start, `client.ts`… |

## Imported by

- [`packages/agent-factory/scripts/`](../../../agent-factory/scripts.md)
- [`packages/harness-bridge/src/pi/`](../pi.md)
- [`packages/harness-bridge/src/pi/service/`](service.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OPERATIONS`](wire/operations.ts.md#interface-OPERATIONS) | constant | ×28 | ×28 | The built-in operation groups. | `packages/harness-bridge/src/pi/wire/operations.ts:295-323` |
| [`LineSplitter`](wire/protocol.ts.md#interface-LineSplitter) | class | ×4 | ×4 | Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives. | `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` |
| [`SESSION_METHODS`](wire/operations.ts.md#interface-SESSION_METHODS) | constant | ×4 | ×14 | What the sessions themselves answer, in no operation group. | `packages/harness-bridge/src/pi/wire/operations.ts:83-91` |
| [`STEP_HOOK_METHODS`](wire/operations.ts.md#interface-STEP_HOOK_METHODS) | constant | ×4 | ×9 | What `runHooks.ts` calls for `afterStep`; `nextStep` answers `null` when no step came within the long poll. | `packages/harness-bridge/src/pi/wire/operations.ts:272-277` |
| [`ServiceMethod`](wire/protocol.ts.md#interface-ServiceMethod) | type | ×4 | ×10 | The name of a service method; its type carries the method's input and output, which no value holds. | `packages/harness-bridge/src/pi/wire/protocol.ts:29` |
| [`TURN_LEFT_WITHOUT_END`](wire/operations.ts.md#interface-TURN_LEFT_WITHOUT_END) | constant | ×4 | ×3 | The result of a turn without an end that no process runs any more. | `packages/harness-bridge/src/pi/wire/operations.ts:337-341` |
| [`ToolGate`](wire/operations.ts.md#interface-ToolGate) | type | ×4 | ×6 | What a session with a `beforeTool` hook is created with. | `packages/harness-bridge/src/pi/wire/operations.ts:64` |
| [`defaultSessionsDir`](wire/paths.ts.md#interface-defaultSessionsDir) | function | ×4 | ×5 | The directory of the session files a Pi service serves for `agentDir` when the consumer names none: Pi's own. | `packages/harness-bridge/src/pi/wire/paths.ts:35-37` |
| [`BTW_METHODS`](wire/operations.ts.md#interface-BTW_METHODS) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:251-253` |
| [`CORE_METHODS`](wire/protocol.ts.md#interface-CORE_METHODS) | constant | ×3 | ×7 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` |
| [`ClientFrame`](wire/protocol.ts.md#interface-ClientFrame) | type | ×3 | ×5 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` |
| [`MODEL_REQUEST_METHODS`](wire/operations.ts.md#interface-MODEL_REQUEST_METHODS) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:279-281` |
| [`NextAskInput`](wire/operations.ts.md#interface-NextAskInput) | type | ×3 | ×5 | `deciding`: the request ids of the asks the caller is deciding now, which it is not offered again. | `packages/harness-bridge/src/pi/wire/operations.ts:256` |
| [`RUN_USAGE_METHODS`](wire/operations.ts.md#interface-RUN_USAGE_METHODS) | constant | ×3 | ×3 | Long-polled for the `onUsage` hook. | `packages/harness-bridge/src/pi/wire/operations.ts:198-200` |
| [`TOOL_HOOK_METHODS`](wire/operations.ts.md#interface-TOOL_HOOK_METHODS) | constant | ×3 | ×7 | What `runHooks.ts` calls for `beforeTool`; `nextCall` answers `null` when no call came within the long poll. | `packages/harness-bridge/src/pi/wire/operations.ts:262-266` |
| [`TURN_CONTROL_METHODS`](wire/operations.ts.md#interface-TURN_CONTROL_METHODS) | constant | ×3 | ×15 |  | `packages/harness-bridge/src/pi/wire/operations.ts:105-113` |
| [`decodeFrameOrNull`](wire/protocol.ts.md#interface-decodeFrameOrNull) | function | ×3 | ×3 | The frame a line holds, or `null` for a line that is no JSON. | `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` |
| [`encodeFrame`](wire/protocol.ts.md#interface-encodeFrame) | function | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` |
| [`servicePaths`](wire/paths.ts.md#interface-servicePaths) | function | ×3 | ×6 |  | `packages/harness-bridge/src/pi/wire/paths.ts:39-48` |
| [`CHECKPOINT_METHODS`](wire/operations.ts.md#interface-CHECKPOINT_METHODS) | constant | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/operations.ts:232-236` |
| [`COMMAND_METHODS`](wire/operations.ts.md#interface-COMMAND_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:122-125` |
| [`CONTEXT_USAGE_METHODS`](wire/operations.ts.md#interface-CONTEXT_USAGE_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:133-136` |
| [`CreateSessionInput`](wire/operations.ts.md#interface-CreateSessionInput) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:66-78` |
| [`DIALOG_METHODS`](wire/operations.ts.md#interface-DIALOG_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:115-118` |
| [`EventScope`](wire/protocol.ts.md#interface-EventScope) | type | ×2 | ×13 | Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`). | `packages/harness-bridge/src/pi/wire/protocol.ts:24` |
| [`FORK_METHODS`](wire/operations.ts.md#interface-FORK_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:241-243` |
| [`IMAGE_METHODS`](wire/operations.ts.md#interface-IMAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:175-177` |
| [`INJECTED_CONTEXT_METHODS`](wire/operations.ts.md#interface-INJECTED_CONTEXT_METHODS) | constant | ×2 | ×4 | The `Engine` operation `injectContext`, without and with a `key`. | `packages/harness-bridge/src/pi/wire/operations.ts:139-142` |
| [`ListOptions`](wire/operations.ts.md#interface-ListOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:80` |
| [`MARK_METHODS`](wire/operations.ts.md#interface-MARK_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:202-205` |
| [`MODEL_SWITCH_METHODS`](wire/operations.ts.md#interface-MODEL_SWITCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:129-131` |
| [`MOVE_SESSION_METHODS`](wire/operations.ts.md#interface-MOVE_SESSION_METHODS) | constant | ×2 | ×4 | The `Engine` operation `moveSession`, without and with `readOnly`. | `packages/harness-bridge/src/pi/wire/operations.ts:170-173` |
| [`PROTOCOL_VERSION`](wire/protocol.ts.md#interface-PROTOCOL_VERSION) | constant | ×2 | ×2 | Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new… | `packages/harness-bridge/src/pi/wire/protocol.ts:40` |
| [`RENAME_METHODS`](wire/operations.ts.md#interface-RENAME_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:218-220` |
| [`RESOURCE_USAGE_METHODS`](wire/operations.ts.md#interface-RESOURCE_USAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:283-285` |
| [`RunUsageReport`](wire/operations.ts.md#interface-RunUsageReport) | type | ×2 | ×2 | The latest usage update of a session's turns. | `packages/harness-bridge/src/pi/wire/operations.ts:188` |
| [`SEARCH_METHODS`](wire/operations.ts.md#interface-SEARCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:224-226` |
| [`SESSION_DELETION_METHODS`](wire/operations.ts.md#interface-SESSION_DELETION_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:245-247` |
| [`SET_AGENT_METHODS`](wire/operations.ts.md#interface-SET_AGENT_METHODS) | constant | ×2 | ×6 | The `WithConnectors` pair is `createSession` and `setAgent` of a definition with an `McpServer` that has `signIn` or… | `packages/harness-bridge/src/pi/wire/operations.ts:150-154` |
| [`ServiceFrame`](wire/protocol.ts.md#interface-ServiceFrame) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:76-79` |
| [`ServiceInfo`](wire/protocol.ts.md#interface-ServiceInfo) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` |
| [`ServiceLaunch`](wire/serviceLaunch.ts.md#interface-ServiceLaunch) | type | ×2 | ×5 | How a client starts a service: its settings plus what tests add. | `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:18-23` |
| [`ServicePaths`](wire/paths.ts.md#interface-ServicePaths) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/paths.ts:18-27` |
| [`ServiceSettings`](wire/serviceLaunch.ts.md#interface-ServiceSettings) | type | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:4-15` |
| [`SetAgentInput`](wire/operations.ts.md#interface-SetAgentInput) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:144` |
| [`StepAsk`](wire/operations.ts.md#interface-StepAsk) | type | ×2 | ×4 | A step waiting for its decision. | `packages/harness-bridge/src/pi/wire/operations.ts:269` |
| [`TOOL_LIMIT_METHODS`](wire/operations.ts.md#interface-TOOL_LIMIT_METHODS) | constant | ×2 | ×8 | `createSession` and `setAgent` of a definition that limits tools; inputs and outputs as without a limit. The… | `packages/harness-bridge/src/pi/wire/operations.ts:160-165` |
| [`ToolCallAsk`](wire/operations.ts.md#interface-ToolCallAsk) | type | ×2 | ×4 | A call waiting for its decision. | `packages/harness-bridge/src/pi/wire/operations.ts:259` |
| [`VISIBILITY_METHODS`](wire/operations.ts.md#interface-VISIBILITY_METHODS) | constant | ×2 | ×8 | `createSession` and `fork` of a hidden session and `list` with `visibility`, whatever else they are given; inputs and… | `packages/harness-bridge/src/pi/wire/operations.ts:211-216` |
| [`defaultStateDir`](wire/paths.ts.md#interface-defaultStateDir) | function | ×2 | ×2 | The state dir a Pi service uses for `agentDir` when the consumer names none. | `packages/harness-bridge/src/pi/wire/paths.ts:30-32` |
| [`isInside`](wire/paths.ts.md#interface-isInside) | function | ×2 | ×3 | Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed). | `packages/harness-bridge/src/pi/wire/paths.ts:51-55` |
| [`piBareCapabilities`](wire/operations.ts.md#interface-piBareCapabilities) | function | ×2 | ×2 | The capabilities of `pi-bare` with the built-in groups and `extraGroups`. | `packages/harness-bridge/src/pi/wire/operations.ts:326-328` |
| [`readSourceFingerprint`](wire/sourceFingerprint.ts.md#interface-readSourceFingerprint) | function | ×2 | ×2 | Reads the sources anew at each call; throws when one cannot be read. | `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:15-24` |
| [`BtwInput`](wire/operations.ts.md#interface-BtwInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:249` |
| [`Delivery`](wire/operations.ts.md#interface-Delivery) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:98` |
| [`ForkInput`](wire/operations.ts.md#interface-ForkInput) | type | ×1 | ×3 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/wire/operations.ts:239` |
| [`LIFECYCLE_METHODS`](wire/operations.ts.md#interface-LIFECYCLE_METHODS) | constant | ×1 | ×1 | Closes the session's Pi process when no turn runs; only tests call it. | `packages/harness-bridge/src/pi/wire/operations.ts:180-182` |
| [`OperationDeclaration`](wire/operations.ts.md#interface-OperationDeclaration) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:287-292` |
| [`RemoveTurnInput`](wire/operations.ts.md#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:230` |
| [`RewindInput`](wire/operations.ts.md#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:228` |
| [`RunCommandInput`](wire/operations.ts.md#interface-RunCommandInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:120` |
| [`RunUsagePoll`](wire/operations.ts.md#interface-RunUsagePoll) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:190-195` |
| [`RunUsageQuery`](wire/operations.ts.md#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `packages/harness-bridge/src/pi/wire/operations.ts:185` |
| [`SearchInput`](wire/operations.ts.md#interface-SearchInput) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:222` |
| [`SendInput`](wire/operations.ts.md#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:100` |
| [`SessionInput`](wire/operations.ts.md#interface-SessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:55` |
| [`SessionPageInput`](wire/operations.ts.md#interface-SessionPageInput) | type | ×1 | ×2 | A page of a session's list, by the offset cursor the service pages by. | `packages/harness-bridge/src/pi/wire/operations.ts:58` |
| [`SetModelInput`](wire/operations.ts.md#interface-SetModelInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:127` |
| [`WireImage`](wire/operations.ts.md#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:93` |
| [`WireMessage`](wire/operations.ts.md#interface-WireMessage) | type | ×1 | ×1 | A message as it crosses the wire: its text parts joined, its image parts as they are. | `packages/harness-bridge/src/pi/wire/operations.ts:96` |
| [`decodeEngineError`](wire/protocol.ts.md#interface-decodeEngineError) | function | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:119-123` |
| [`encodeEngineError`](wire/protocol.ts.md#interface-encodeEngineError) | function | ×1 | ×2 |  | `packages/harness-bridge/src/pi/wire/protocol.ts:114-117` |
| [`servedMethods`](wire/operations.ts.md#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/wire/operations.ts:331-334` |

**`OPERATIONS`** · `packages/harness-bridge/src/pi/wire/operations.ts:295-323` · constant · ×28 files · ×28 uses

```ts
export const OPERATIONS
```

The built-in operation groups.

**`LineSplitter`** · `packages/harness-bridge/src/pi/wire/protocol.ts:129-138` · class · ×4 files · ×4 uses

```ts
export class LineSplitter
```

Splits a stream of text chunks into complete lines, holding a partial last line until its end arrives.
- Only the new chunk is searched: searching the held part again would cost the square of a line's length

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:83-91` · constant · ×4 files · ×14 uses

```ts
export const SESSION_METHODS
```

What the sessions themselves answer, in no operation group.

**`STEP_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:272-277` · constant · ×4 files · ×9 uses

```ts
export const STEP_HOOK_METHODS
```

What `runHooks.ts` calls for `afterStep`; `nextStep` answers `null` when no step came within the long poll.

**`ServiceMethod`** · `packages/harness-bridge/src/pi/wire/protocol.ts:29` · type · ×4 files · ×10 uses

```ts
export type ServiceMethod<Input, Output>
```

The name of a service method; its type carries the method's input and output, which no value holds.

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/wire/operations.ts:337-341` · constant · ×4 files · ×3 uses

```ts
export const TURN_LEFT_WITHOUT_END: TurnResult
```

The result of a turn without an end that no process runs any more.

**`ToolGate`** · `packages/harness-bridge/src/pi/wire/operations.ts:64` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

What a session with a `beforeTool` hook is created with.

**`defaultSessionsDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:35-37` · function · ×4 files · ×5 uses

```ts
export function defaultSessionsDir(agentDir: string): string
```

The directory of the session files a Pi service serves for `agentDir` when the consumer names none: Pi's own.

**`BTW_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:251-253` · constant · ×3 files · ×3 uses

```ts
export const BTW_METHODS
```

**`CORE_METHODS`** · `packages/harness-bridge/src/pi/wire/protocol.ts:42-48` · constant · ×3 files · ×7 uses

```ts
export const CORE_METHODS
```

**`ClientFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:71-74` · type · ×3 files · ×5 uses

```ts
export type ClientFrame
```

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:279-281` · constant · ×3 files · ×3 uses

```ts
export const MODEL_REQUEST_METHODS
```

**`NextAskInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:256` · type · ×3 files · ×5 uses

```ts
export type NextAskInput
```

`deciding`: the request ids of the asks the caller is deciding now, which it is not offered again.

**`RUN_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:198-200` · constant · ×3 files · ×3 uses

```ts
export const RUN_USAGE_METHODS
```

Long-polled for the `onUsage` hook.

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:262-266` · constant · ×3 files · ×7 uses

```ts
export const TOOL_HOOK_METHODS
```

What `runHooks.ts` calls for `beforeTool`; `nextCall` answers `null` when no call came within the long poll.

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:105-113` · constant · ×3 files · ×15 uses

```ts
export const TURN_CONTROL_METHODS
```

**`decodeFrameOrNull`** · `packages/harness-bridge/src/pi/wire/protocol.ts:88-95` · function · ×3 files · ×3 uses

```ts
export function decodeFrameOrNull<Frame extends ClientFrame | ServiceFrame>(line: string): Frame | null
```

The frame a line holds, or `null` for a line that is no JSON.

**`encodeFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:83-85` · function · ×3 files · ×3 uses

```ts
export function encodeFrame(frame: ClientFrame | ServiceFrame): string
```

**`servicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:39-48` · function · ×3 files · ×6 uses

```ts
export function servicePaths(stateDir: string): ServicePaths
```

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:232-236` · constant · ×2 files · ×6 uses

```ts
export const CHECKPOINT_METHODS
```

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:122-125` · constant · ×2 files · ×4 uses

```ts
export const COMMAND_METHODS
```

**`CONTEXT_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:133-136` · constant · ×2 files · ×4 uses

```ts
export const CONTEXT_USAGE_METHODS
```

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:66-78` · type · ×2 files · ×4 uses

```ts
export type CreateSessionInput
```

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:115-118` · constant · ×2 files · ×4 uses

```ts
export const DIALOG_METHODS
```

**`EventScope`** · `packages/harness-bridge/src/pi/wire/protocol.ts:24` · type · ×2 files · ×13 uses

```ts
export type EventScope
```

Which events a subscription gets: one session's, or the all-scope events of every session (`service/eventLog.ts`).

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:241-243` · constant · ×2 files · ×2 uses

```ts
export const FORK_METHODS
```

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:175-177` · constant · ×2 files · ×2 uses

```ts
export const IMAGE_METHODS
```

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:139-142` · constant · ×2 files · ×4 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

The `Engine` operation `injectContext`, without and with a `key`.

**`ListOptions`** · `packages/harness-bridge/src/pi/wire/operations.ts:80` · type · ×2 files · ×3 uses

```ts
export type ListOptions
```

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:202-205` · constant · ×2 files · ×4 uses

```ts
export const MARK_METHODS
```

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:129-131` · constant · ×2 files · ×2 uses

```ts
export const MODEL_SWITCH_METHODS
```

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:170-173` · constant · ×2 files · ×4 uses

```ts
export const MOVE_SESSION_METHODS
```

The `Engine` operation `moveSession`, without and with `readOnly`.

**`PROTOCOL_VERSION`** · `packages/harness-bridge/src/pi/wire/protocol.ts:40` · constant · ×2 files · ×2 uses

```ts
export const PROTOCOL_VERSION
```

Raised with a change to an existing method's shape, to the core methods or to which events a scope carries; a new
method needs no raise.

**`RENAME_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:218-220` · constant · ×2 files · ×2 uses

```ts
export const RENAME_METHODS
```

**`RESOURCE_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:283-285` · constant · ×2 files · ×2 uses

```ts
export const RESOURCE_USAGE_METHODS
```

**`RunUsageReport`** · `packages/harness-bridge/src/pi/wire/operations.ts:188` · type · ×2 files · ×2 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:224-226` · constant · ×2 files · ×2 uses

```ts
export const SEARCH_METHODS
```

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:245-247` · constant · ×2 files · ×2 uses

```ts
export const SESSION_DELETION_METHODS
```

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:150-154` · constant · ×2 files · ×6 uses

```ts
export const SET_AGENT_METHODS
```

The `WithConnectors` pair is `createSession` and `setAgent` of a definition with an `McpServer` that has `signIn` or
`isOnDemand`, whatever else it holds; inputs and outputs as without one.

**`ServiceFrame`** · `packages/harness-bridge/src/pi/wire/protocol.ts:76-79` · type · ×2 files · ×3 uses

```ts
export type ServiceFrame
```

**`ServiceInfo`** · `packages/harness-bridge/src/pi/wire/protocol.ts:50-60` · type · ×2 files · ×4 uses

```ts
export type ServiceInfo
```

**`ServiceLaunch`** · `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:18-23` · type · ×2 files · ×5 uses

```ts
export type ServiceLaunch
```

How a client starts a service: its settings plus what tests add.

**`ServicePaths`** · `packages/harness-bridge/src/pi/wire/paths.ts:18-27` · type · ×2 files · ×3 uses

```ts
export type ServicePaths
```

**`ServiceSettings`** · `packages/harness-bridge/src/pi/wire/serviceLaunch.ts:4-15` · type · ×2 files · ×6 uses

```ts
export type ServiceSettings
```

**`SetAgentInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:144` · type · ×2 files · ×2 uses

```ts
export type SetAgentInput
```

**`StepAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:269` · type · ×2 files · ×4 uses

```ts
export type StepAsk
```

A step waiting for its decision.

**`TOOL_LIMIT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:160-165` · constant · ×2 files · ×8 uses

```ts
export const TOOL_LIMIT_METHODS
```

`createSession` and `setAgent` of a definition that limits tools; inputs and outputs as without a limit. The
`WithServerTools` pair is for one with an MCP server listing `tools`, with or without a `toolLimit`.

**`ToolCallAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:259` · type · ×2 files · ×4 uses

```ts
export type ToolCallAsk
```

A call waiting for its decision.

**`VISIBILITY_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:211-216` · constant · ×2 files · ×8 uses

```ts
export const VISIBILITY_METHODS
```

`createSession` and `fork` of a hidden session and `list` with `visibility`, whatever else they are given; inputs and
outputs as without it.

**`defaultStateDir`** · `packages/harness-bridge/src/pi/wire/paths.ts:30-32` · function · ×2 files · ×2 uses

```ts
export function defaultStateDir(agentDir: string): string
```

The state dir a Pi service uses for `agentDir` when the consumer names none.

**`isInside`** · `packages/harness-bridge/src/pi/wire/paths.ts:51-55` · function · ×2 files · ×3 uses

```ts
export function isInside(path: string, directory: string): boolean
```

Whether `path` is `directory` or lies below it, by path alone (symlinks are not followed).

**`piBareCapabilities`** · `packages/harness-bridge/src/pi/wire/operations.ts:326-328` · function · ×2 files · ×2 uses

```ts
export function piBareCapabilities(extraGroups: readonly OperationDeclaration[] = []): Capability[]
```

The capabilities of `pi-bare` with the built-in groups and `extraGroups`.

**`readSourceFingerprint`** · `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:15-24` · function · ×2 files · ×2 uses

```ts
export function readSourceFingerprint(extraModules: readonly string[] = []): string
```

Reads the sources anew at each call; throws when one cannot be read.

**`BtwInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:249` · type · ×1 files · ×1 uses

```ts
export type BtwInput
```

**`Delivery`** · `packages/harness-bridge/src/pi/wire/operations.ts:98` · type · ×1 files · ×1 uses

```ts
export type Delivery
```

**`ForkInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:239` · type · ×1 files · ×3 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

**`LIFECYCLE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:180-182` · constant · ×1 files · ×1 uses

```ts
export const LIFECYCLE_METHODS
```

Closes the session's Pi process when no turn runs; only tests call it.

**`OperationDeclaration`** · `packages/harness-bridge/src/pi/wire/operations.ts:287-292` · type · ×1 files · ×1 uses

```ts
export type OperationDeclaration
```

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:230` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

**`RewindInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:228` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

**`RunCommandInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:120` · type · ×1 files · ×1 uses

```ts
export type RunCommandInput
```

**`RunUsagePoll`** · `packages/harness-bridge/src/pi/wire/operations.ts:190-195` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

**`RunUsageQuery`** · `packages/harness-bridge/src/pi/wire/operations.ts:185` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

**`SearchInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:222` · type · ×1 files · ×3 uses

```ts
export type SearchInput
```

**`SendInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:100` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

**`SessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:55` · type · ×1 files · ×1 uses

```ts
export type SessionInput
```

**`SessionPageInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:58` · type · ×1 files · ×2 uses

```ts
export type SessionPageInput
```

A page of a session's list, by the offset cursor the service pages by.

**`SetModelInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:127` · type · ×1 files · ×1 uses

```ts
export type SetModelInput
```

**`WireImage`** · `packages/harness-bridge/src/pi/wire/operations.ts:93` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

**`WireMessage`** · `packages/harness-bridge/src/pi/wire/operations.ts:96` · type · ×1 files · ×1 uses

```ts
export type WireMessage
```

A message as it crosses the wire: its text parts joined, its image parts as they are.

**`decodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:119-123` · function · ×1 files · ×1 uses

```ts
export function decodeEngineError(error: EncodedEngineError): EngineError
```

**`encodeEngineError`** · `packages/harness-bridge/src/pi/wire/protocol.ts:114-117` · function · ×1 files · ×2 uses

```ts
export function encodeEngineError(error: EngineError): EncodedEngineError
```

**`servedMethods`** · `packages/harness-bridge/src/pi/wire/operations.ts:331-334` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationDeclaration[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.
