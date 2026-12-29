# `packages/harness-bridge/src/pi/wire/operations.ts`

Declares the methods the Pi service answers, with their inputs, outputs and the abilities they give.

Consumes:
- The engine contract's types

Provides:
- One declaration per operation group, from which the client call, the service handler and the capabilities are typed
- The list of methods a current service must answer and the capabilities of Pi's harness, extra groups included
- The result of a turn left without an end that no process runs any more

Invariants:
- Loaded into every connecting program: imports nothing of the service
- Removing a method or changing its shape raises `PROTOCOL_VERSION`
- The core methods are declared in `protocol.ts`, not here

Facts:
- A client replaces an idle service of its own protocol version that lacks a method it serves; one of a higher version is kept, and a removed method then rejects `client_outdated`
- Moving a session read-only has a method of its own, since an older service would ignore the flag as an unknown field and give write access
- A group can declare a capability with no method, when the basic session methods carry it or the group only works inside the service

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imports

- [`packages/harness-bridge/src/pi/wire/protocol.ts`](protocol.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../../../agent-factory/scripts/measure-looks.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](../service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](../service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](../service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](../service/contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](../service/dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](../service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/images.ts`](../service/images.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](../service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](../service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveProgress.ts`](../service/liveProgress.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](../service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](../service/marks.ts.md)
- [`packages/harness-bridge/src/pi/service/modelRequests.ts`](../service/modelRequests.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](../service/modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](../service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/rename.ts`](../service/rename.ts.md)
- [`packages/harness-bridge/src/pi/service/resourceUsage.ts`](../service/resourceUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](../service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sendOnce.ts`](../service/sendOnce.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](../service/server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](../service/sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](../service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](../service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](../service/setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](../service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](../service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](../service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/service/visibility.ts`](../service/visibility.ts.md)
- [`packages/harness-bridge/src/pi/service/waitingAsks.ts`](../service/waitingAsks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OPERATIONS`](#interface-OPERATIONS) | constant | ×25 | ×26 |  | `packages/harness-bridge/src/pi/wire/operations.ts:238-266` |
| [`NextAskInput`](#interface-NextAskInput) | type | ×4 | ×5 | `deciding`: the request ids of the asks the caller is deciding now, which it is not offered again. | `packages/harness-bridge/src/pi/wire/operations.ts:204` |
| [`SESSION_METHODS`](#interface-SESSION_METHODS) | constant | ×4 | ×14 | What a service answers whatever its operation groups. | `packages/harness-bridge/src/pi/wire/operations.ts:72-80` |
| [`TURN_LEFT_WITHOUT_END`](#interface-TURN_LEFT_WITHOUT_END) | constant | ×4 | ×3 | The result of a turn without an end that no process runs any more. | `packages/harness-bridge/src/pi/wire/operations.ts:280-284` |
| [`ToolGate`](#interface-ToolGate) | type | ×4 | ×6 | What a session with a `beforeTool` hook is created with. | `packages/harness-bridge/src/pi/wire/operations.ts:54` |
| [`BTW_METHODS`](#interface-BTW_METHODS) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:199-201` |
| [`MODEL_REQUEST_METHODS`](#interface-MODEL_REQUEST_METHODS) | constant | ×3 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:224-226` |
| [`STEP_HOOK_METHODS`](#interface-STEP_HOOK_METHODS) | constant | ×3 | ×7 | `nextStep` is a long poll: `null` when no step came meanwhile. | `packages/harness-bridge/src/pi/wire/operations.ts:218-222` |
| [`TOOL_HOOK_METHODS`](#interface-TOOL_HOOK_METHODS) | constant | ×3 | ×7 | `nextCall` is a long poll: `null` when no call came meanwhile. | `packages/harness-bridge/src/pi/wire/operations.ts:209-213` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×3 | ×15 |  | `packages/harness-bridge/src/pi/wire/operations.ts:94-102` |
| [`CHECKPOINT_METHODS`](#interface-CHECKPOINT_METHODS) | constant | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/operations.ts:179-183` |
| [`COMMAND_METHODS`](#interface-COMMAND_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:117-120` |
| [`CONTEXT_USAGE_METHODS`](#interface-CONTEXT_USAGE_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:128-131` |
| [`CreateSessionInput`](#interface-CreateSessionInput) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:56-67` |
| [`DIALOG_METHODS`](#interface-DIALOG_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:110-113` |
| [`FORK_METHODS`](#interface-FORK_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:188-190` |
| [`IMAGE_METHODS`](#interface-IMAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:152-154` |
| [`INJECTED_CONTEXT_METHODS`](#interface-INJECTED_CONTEXT_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:133-136` |
| [`ListOptions`](#interface-ListOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:69` |
| [`MARK_METHODS`](#interface-MARK_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:156-159` |
| [`MODEL_SWITCH_METHODS`](#interface-MODEL_SWITCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:124-126` |
| [`MOVE_SESSION_METHODS`](#interface-MOVE_SESSION_METHODS) | constant | ×2 | ×4 | Read-only has a method of its own: an older service would ignore it as a field and give write access. | `packages/harness-bridge/src/pi/wire/operations.ts:147-150` |
| [`RENAME_METHODS`](#interface-RENAME_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:165-167` |
| [`RESOURCE_USAGE_METHODS`](#interface-RESOURCE_USAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:228-230` |
| [`SEARCH_METHODS`](#interface-SEARCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:171-173` |
| [`SEND_ONCE_METHODS`](#interface-SEND_ONCE_METHODS) | constant | ×2 | ×4 | `key`: the caller's own id of the message, unique in the session. | `packages/harness-bridge/src/pi/wire/operations.ts:105-108` |
| [`SESSION_DELETION_METHODS`](#interface-SESSION_DELETION_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:192-195` |
| [`SET_AGENT_METHODS`](#interface-SET_AGENT_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:140-142` |
| [`StepAsk`](#interface-StepAsk) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:215` |
| [`ToolCallAsk`](#interface-ToolCallAsk) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:206` |
| [`VISIBILITY_METHODS`](#interface-VISIBILITY_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:161-163` |
| [`piBareCapabilities`](#interface-piBareCapabilities) | function | ×2 | ×2 | What Pi's harness declares with the built-in groups and `extraGroups`. | `packages/harness-bridge/src/pi/wire/operations.ts:269-271` |
| [`BtwInput`](#interface-BtwInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:197` |
| [`Delivery`](#interface-Delivery) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:87` |
| [`ForkInput`](#interface-ForkInput) | type | ×1 | ×3 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/wire/operations.ts:186` |
| [`OperationDeclaration`](#interface-OperationDeclaration) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:232-236` |
| [`RemoveTurnInput`](#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:177` |
| [`RewindInput`](#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:175` |
| [`RunCommandInput`](#interface-RunCommandInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:115` |
| [`SearchInput`](#interface-SearchInput) | type | ×1 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:169` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:89` |
| [`SessionInput`](#interface-SessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:45` |
| [`SessionPageInput`](#interface-SessionPageInput) | type | ×1 | ×2 | `cursor`: how many items to skip. | `packages/harness-bridge/src/pi/wire/operations.ts:48` |
| [`SetAgentInput`](#interface-SetAgentInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:138` |
| [`SetModelInput`](#interface-SetModelInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:122` |
| [`WireImage`](#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:82` |
| [`WireMessage`](#interface-WireMessage) | type | ×1 | ×1 | A message as it crosses the wire: its text parts joined, its image parts as they are. | `packages/harness-bridge/src/pi/wire/operations.ts:85` |
| [`servedMethods`](#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/wire/operations.ts:274-277` |
| [`MoveSessionInput`](#interface-MoveSessionInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/wire/operations.ts:144` |
| [`PendingInput`](#interface-PendingInput) | type | ×0 | ×0 | `message`: the id of a pending message. | `packages/harness-bridge/src/pi/wire/operations.ts:92` |
| [`WireHarness`](#interface-WireHarness) | type | ×0 | ×0 | A harness as it crosses the wire: its capabilities as an array. | `packages/harness-bridge/src/pi/wire/operations.ts:51` |

<a id="interface-OPERATIONS"></a>

**`OPERATIONS`** · `packages/harness-bridge/src/pi/wire/operations.ts:238-266` · constant · ×25 files · ×26 uses

```ts
export const OPERATIONS
```

<a id="interface-NextAskInput"></a>

**`NextAskInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:204` · type · ×4 files · ×5 uses

```ts
export type NextAskInput
```

`deciding`: the request ids of the asks the caller is deciding now, which it is not offered again.

<a id="interface-SESSION_METHODS"></a>

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:72-80` · constant · ×4 files · ×14 uses

```ts
export const SESSION_METHODS
```

What a service answers whatever its operation groups.

<a id="interface-TURN_LEFT_WITHOUT_END"></a>

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/wire/operations.ts:280-284` · constant · ×4 files · ×3 uses

```ts
export const TURN_LEFT_WITHOUT_END: TurnResult
```

The result of a turn without an end that no process runs any more.

<a id="interface-ToolGate"></a>

**`ToolGate`** · `packages/harness-bridge/src/pi/wire/operations.ts:54` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

What a session with a `beforeTool` hook is created with.

<a id="interface-BTW_METHODS"></a>

**`BTW_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:199-201` · constant · ×3 files · ×3 uses

```ts
export const BTW_METHODS
```

<a id="interface-MODEL_REQUEST_METHODS"></a>

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:224-226` · constant · ×3 files · ×3 uses

```ts
export const MODEL_REQUEST_METHODS
```

<a id="interface-STEP_HOOK_METHODS"></a>

**`STEP_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:218-222` · constant · ×3 files · ×7 uses

```ts
export const STEP_HOOK_METHODS
```

`nextStep` is a long poll: `null` when no step came meanwhile.

<a id="interface-TOOL_HOOK_METHODS"></a>

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:209-213` · constant · ×3 files · ×7 uses

```ts
export const TOOL_HOOK_METHODS
```

`nextCall` is a long poll: `null` when no call came meanwhile.

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:94-102` · constant · ×3 files · ×15 uses

```ts
export const TURN_CONTROL_METHODS
```

<a id="interface-CHECKPOINT_METHODS"></a>

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:179-183` · constant · ×2 files · ×6 uses

```ts
export const CHECKPOINT_METHODS
```

<a id="interface-COMMAND_METHODS"></a>

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:117-120` · constant · ×2 files · ×4 uses

```ts
export const COMMAND_METHODS
```

<a id="interface-CONTEXT_USAGE_METHODS"></a>

**`CONTEXT_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:128-131` · constant · ×2 files · ×4 uses

```ts
export const CONTEXT_USAGE_METHODS
```

<a id="interface-CreateSessionInput"></a>

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:56-67` · type · ×2 files · ×3 uses

```ts
export type CreateSessionInput
```

<a id="interface-DIALOG_METHODS"></a>

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:110-113` · constant · ×2 files · ×4 uses

```ts
export const DIALOG_METHODS
```

<a id="interface-FORK_METHODS"></a>

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:188-190` · constant · ×2 files · ×2 uses

```ts
export const FORK_METHODS
```

<a id="interface-IMAGE_METHODS"></a>

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:152-154` · constant · ×2 files · ×2 uses

```ts
export const IMAGE_METHODS
```

<a id="interface-INJECTED_CONTEXT_METHODS"></a>

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:133-136` · constant · ×2 files · ×4 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

<a id="interface-ListOptions"></a>

**`ListOptions`** · `packages/harness-bridge/src/pi/wire/operations.ts:69` · type · ×2 files · ×3 uses

```ts
export type ListOptions
```

<a id="interface-MARK_METHODS"></a>

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:156-159` · constant · ×2 files · ×4 uses

```ts
export const MARK_METHODS
```

<a id="interface-MODEL_SWITCH_METHODS"></a>

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:124-126` · constant · ×2 files · ×2 uses

```ts
export const MODEL_SWITCH_METHODS
```

<a id="interface-MOVE_SESSION_METHODS"></a>

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:147-150` · constant · ×2 files · ×4 uses

```ts
export const MOVE_SESSION_METHODS
```

Read-only has a method of its own: an older service would ignore it as a field and give write access.

<a id="interface-RENAME_METHODS"></a>

**`RENAME_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:165-167` · constant · ×2 files · ×2 uses

```ts
export const RENAME_METHODS
```

<a id="interface-RESOURCE_USAGE_METHODS"></a>

**`RESOURCE_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:228-230` · constant · ×2 files · ×2 uses

```ts
export const RESOURCE_USAGE_METHODS
```

<a id="interface-SEARCH_METHODS"></a>

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:171-173` · constant · ×2 files · ×2 uses

```ts
export const SEARCH_METHODS
```

<a id="interface-SEND_ONCE_METHODS"></a>

**`SEND_ONCE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:105-108` · constant · ×2 files · ×4 uses

```ts
export const SEND_ONCE_METHODS
```

`key`: the caller's own id of the message, unique in the session.

<a id="interface-SESSION_DELETION_METHODS"></a>

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:192-195` · constant · ×2 files · ×4 uses

```ts
export const SESSION_DELETION_METHODS
```

<a id="interface-SET_AGENT_METHODS"></a>

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:140-142` · constant · ×2 files · ×2 uses

```ts
export const SET_AGENT_METHODS
```

<a id="interface-StepAsk"></a>

**`StepAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:215` · type · ×2 files · ×4 uses

```ts
export type StepAsk
```

<a id="interface-ToolCallAsk"></a>

**`ToolCallAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:206` · type · ×2 files · ×4 uses

```ts
export type ToolCallAsk
```

<a id="interface-VISIBILITY_METHODS"></a>

**`VISIBILITY_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:161-163` · constant · ×2 files · ×2 uses

```ts
export const VISIBILITY_METHODS
```

<a id="interface-piBareCapabilities"></a>

**`piBareCapabilities`** · `packages/harness-bridge/src/pi/wire/operations.ts:269-271` · function · ×2 files · ×2 uses

```ts
export function piBareCapabilities(extraGroups: readonly OperationDeclaration[] = []): Capability[]
```

What Pi's harness declares with the built-in groups and `extraGroups`.

<a id="interface-BtwInput"></a>

**`BtwInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:197` · type · ×1 files · ×1 uses

```ts
export type BtwInput
```

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/pi/wire/operations.ts:87` · type · ×1 files · ×1 uses

```ts
export type Delivery
```

<a id="interface-ForkInput"></a>

**`ForkInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:186` · type · ×1 files · ×3 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

<a id="interface-OperationDeclaration"></a>

**`OperationDeclaration`** · `packages/harness-bridge/src/pi/wire/operations.ts:232-236` · type · ×1 files · ×1 uses

```ts
export type OperationDeclaration
```

<a id="interface-RemoveTurnInput"></a>

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:177` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

<a id="interface-RewindInput"></a>

**`RewindInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:175` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

<a id="interface-RunCommandInput"></a>

**`RunCommandInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:115` · type · ×1 files · ×1 uses

```ts
export type RunCommandInput
```

<a id="interface-SearchInput"></a>

**`SearchInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:169` · type · ×1 files · ×3 uses

```ts
export type SearchInput
```

<a id="interface-SendInput"></a>

**`SendInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:89` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-SessionInput"></a>

**`SessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:45` · type · ×1 files · ×1 uses

```ts
export type SessionInput
```

<a id="interface-SessionPageInput"></a>

**`SessionPageInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:48` · type · ×1 files · ×2 uses

```ts
export type SessionPageInput
```

`cursor`: how many items to skip.

<a id="interface-SetAgentInput"></a>

**`SetAgentInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:138` · type · ×1 files · ×1 uses

```ts
export type SetAgentInput
```

<a id="interface-SetModelInput"></a>

**`SetModelInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:122` · type · ×1 files · ×1 uses

```ts
export type SetModelInput
```

<a id="interface-WireImage"></a>

**`WireImage`** · `packages/harness-bridge/src/pi/wire/operations.ts:82` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

<a id="interface-WireMessage"></a>

**`WireMessage`** · `packages/harness-bridge/src/pi/wire/operations.ts:85` · type · ×1 files · ×1 uses

```ts
export type WireMessage
```

A message as it crosses the wire: its text parts joined, its image parts as they are.

<a id="interface-servedMethods"></a>

**`servedMethods`** · `packages/harness-bridge/src/pi/wire/operations.ts:274-277` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationDeclaration[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

<a id="interface-MoveSessionInput"></a>

**`MoveSessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:144` · type · ×0 files · ×0 uses

```ts
export type MoveSessionInput
```

<a id="interface-PendingInput"></a>

**`PendingInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:92` · type · ×0 files · ×0 uses

```ts
export type PendingInput
```

`message`: the id of a pending message.

<a id="interface-WireHarness"></a>

**`WireHarness`** · `packages/harness-bridge/src/pi/wire/operations.ts:51` · type · ×0 files · ×0 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.
