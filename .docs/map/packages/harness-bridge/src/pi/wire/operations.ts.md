# `packages/harness-bridge/src/pi/wire/operations.ts`

The operations a Pi service answers, declared once for both sides: per operation group its service methods, each with…

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imports

- [`packages/harness-bridge/src/pi/wire/protocol.ts`](protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](../service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](../service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](../service/commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextEdits.ts`](../service/contextEdits.ts.md)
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
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](../service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](../service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](../service/sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](../service/sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](../service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](../service/setAgent.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](../service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/structuredOutput.ts`](../service/structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](../service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolLimit.ts`](../service/toolLimit.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](../service/turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OPERATIONS`](#interface-OPERATIONS) | constant | ×27 | ×27 | The built-in operation groups. | `packages/harness-bridge/src/pi/wire/operations.ts:268-295` |
| [`TURN_LEFT_WITHOUT_END`](#interface-TURN_LEFT_WITHOUT_END) | constant | ×4 | ×3 | The result of a turn without an end that no process runs any more. | `packages/harness-bridge/src/pi/wire/operations.ts:309-313` |
| [`ToolGate`](#interface-ToolGate) | type | ×4 | ×6 | What a session with a `beforeTool` hook is created with. | `packages/harness-bridge/src/pi/wire/operations.ts:62` |
| [`NextAskInput`](#interface-NextAskInput) | type | ×3 | ×5 | `deciding`: the request ids of the asks the caller is deciding now, which it is not offered again. | `packages/harness-bridge/src/pi/wire/operations.ts:229` |
| [`SESSION_METHODS`](#interface-SESSION_METHODS) | constant | ×3 | ×12 | What the sessions themselves answer, in no operation group. | `packages/harness-bridge/src/pi/wire/operations.ts:80-88` |
| [`STEP_HOOK_METHODS`](#interface-STEP_HOOK_METHODS) | constant | ×3 | ×8 | What `runHooks.ts` calls for `afterStep`; `nextStep` answers `null` when no step came within the long poll. | `packages/harness-bridge/src/pi/wire/operations.ts:245-250` |
| [`BTW_METHODS`](#interface-BTW_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:224-226` |
| [`CHECKPOINT_METHODS`](#interface-CHECKPOINT_METHODS) | constant | ×2 | ×6 |  | `packages/harness-bridge/src/pi/wire/operations.ts:205-209` |
| [`COMMAND_METHODS`](#interface-COMMAND_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:119-122` |
| [`CONTEXT_USAGE_METHODS`](#interface-CONTEXT_USAGE_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:130-133` |
| [`CreateSessionInput`](#interface-CreateSessionInput) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:64-75` |
| [`DIALOG_METHODS`](#interface-DIALOG_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:112-115` |
| [`FORK_METHODS`](#interface-FORK_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:214-216` |
| [`IMAGE_METHODS`](#interface-IMAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:159-161` |
| [`INJECTED_CONTEXT_METHODS`](#interface-INJECTED_CONTEXT_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:135-137` |
| [`ListOptions`](#interface-ListOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/pi/wire/operations.ts:77` |
| [`MARK_METHODS`](#interface-MARK_METHODS) | constant | ×2 | ×4 |  | `packages/harness-bridge/src/pi/wire/operations.ts:186-189` |
| [`MODEL_REQUEST_METHODS`](#interface-MODEL_REQUEST_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:252-254` |
| [`MODEL_SWITCH_METHODS`](#interface-MODEL_SWITCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:126-128` |
| [`MOVE_SESSION_METHODS`](#interface-MOVE_SESSION_METHODS) | constant | ×2 | ×4 | The `Engine` operation `moveSession`, without and with `readOnly`. | `packages/harness-bridge/src/pi/wire/operations.ts:154-157` |
| [`RENAME_METHODS`](#interface-RENAME_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:191-193` |
| [`RESOURCE_USAGE_METHODS`](#interface-RESOURCE_USAGE_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:256-258` |
| [`RUN_USAGE_METHODS`](#interface-RUN_USAGE_METHODS) | constant | ×2 | ×2 | Long-polled for the `onUsage` hook. | `packages/harness-bridge/src/pi/wire/operations.ts:182-184` |
| [`RunUsageReport`](#interface-RunUsageReport) | type | ×2 | ×2 | The latest usage update of a session's turns. | `packages/harness-bridge/src/pi/wire/operations.ts:172` |
| [`SEARCH_METHODS`](#interface-SEARCH_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:197-199` |
| [`SESSION_DELETION_METHODS`](#interface-SESSION_DELETION_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:218-220` |
| [`SET_AGENT_METHODS`](#interface-SET_AGENT_METHODS) | constant | ×2 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:141-143` |
| [`StepAsk`](#interface-StepAsk) | type | ×2 | ×4 | A step waiting for its decision. | `packages/harness-bridge/src/pi/wire/operations.ts:242` |
| [`TOOL_HOOK_METHODS`](#interface-TOOL_HOOK_METHODS) | constant | ×2 | ×6 | What `runHooks.ts` calls for `beforeTool`; `nextCall` answers `null` when no call came within the long poll. | `packages/harness-bridge/src/pi/wire/operations.ts:235-239` |
| [`TOOL_LIMIT_METHODS`](#interface-TOOL_LIMIT_METHODS) | constant | ×2 | ×4 | `createSession` and `setAgent` of a definition with a `toolLimit`; inputs and outputs as without one. | `packages/harness-bridge/src/pi/wire/operations.ts:146-149` |
| [`TURN_CONTROL_METHODS`](#interface-TURN_CONTROL_METHODS) | constant | ×2 | ×14 |  | `packages/harness-bridge/src/pi/wire/operations.ts:102-110` |
| [`ToolCallAsk`](#interface-ToolCallAsk) | type | ×2 | ×4 | A call waiting for its decision. | `packages/harness-bridge/src/pi/wire/operations.ts:232` |
| [`piBareCapabilities`](#interface-piBareCapabilities) | function | ×2 | ×2 | The capabilities of `pi-bare` with the built-in groups and `extraGroups`. | `packages/harness-bridge/src/pi/wire/operations.ts:298-300` |
| [`BtwInput`](#interface-BtwInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:222` |
| [`Delivery`](#interface-Delivery) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:95` |
| [`ForkInput`](#interface-ForkInput) | type | ×1 | ×3 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/wire/operations.ts:212` |
| [`LIFECYCLE_METHODS`](#interface-LIFECYCLE_METHODS) | constant | ×1 | ×1 | Closes the session's Pi process when no turn runs; only tests call it. | `packages/harness-bridge/src/pi/wire/operations.ts:164-166` |
| [`OperationDeclaration`](#interface-OperationDeclaration) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:260-265` |
| [`RemoveTurnInput`](#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:203` |
| [`RewindInput`](#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:201` |
| [`RunCommandInput`](#interface-RunCommandInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:117` |
| [`RunUsagePoll`](#interface-RunUsagePoll) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:174-179` |
| [`RunUsageQuery`](#interface-RunUsageQuery) | type | ×1 | ×1 | `after`: the version of the last answer the caller read; without it the call answers at once. | `packages/harness-bridge/src/pi/wire/operations.ts:169` |
| [`SearchInput`](#interface-SearchInput) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/wire/operations.ts:195` |
| [`SendInput`](#interface-SendInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:97` |
| [`SessionInput`](#interface-SessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:53` |
| [`SetAgentInput`](#interface-SetAgentInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:139` |
| [`SetModelInput`](#interface-SetModelInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:124` |
| [`WireImage`](#interface-WireImage) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/wire/operations.ts:90` |
| [`WireMessage`](#interface-WireMessage) | type | ×1 | ×1 | A message as it crosses the wire: its text parts joined, its image parts as they are. | `packages/harness-bridge/src/pi/wire/operations.ts:93` |
| [`servedMethods`](#interface-servedMethods) | function | ×1 | ×1 | Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. | `packages/harness-bridge/src/pi/wire/operations.ts:303-306` |
| [`MoveSessionInput`](#interface-MoveSessionInput) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/wire/operations.ts:151` |
| [`PendingInput`](#interface-PendingInput) | type | ×0 | ×0 | `message`: the id of a pending message. | `packages/harness-bridge/src/pi/wire/operations.ts:100` |
| [`SessionPageInput`](#interface-SessionPageInput) | type | ×0 | ×0 | A page of a session's list, by the offset cursor the service pages by. | `packages/harness-bridge/src/pi/wire/operations.ts:56` |
| [`WireHarness`](#interface-WireHarness) | type | ×0 | ×0 | A harness as it crosses the wire: its capabilities as an array. | `packages/harness-bridge/src/pi/wire/operations.ts:59` |

<a id="interface-OPERATIONS"></a>

**`OPERATIONS`** · `packages/harness-bridge/src/pi/wire/operations.ts:268-295` · constant · ×27 files · ×27 uses

```ts
export const OPERATIONS
```

The built-in operation groups.

<a id="interface-TURN_LEFT_WITHOUT_END"></a>

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/wire/operations.ts:309-313` · constant · ×4 files · ×3 uses

```ts
export const TURN_LEFT_WITHOUT_END: TurnResult
```

The result of a turn without an end that no process runs any more.

<a id="interface-ToolGate"></a>

**`ToolGate`** · `packages/harness-bridge/src/pi/wire/operations.ts:62` · type · ×4 files · ×6 uses

```ts
export type ToolGate
```

What a session with a `beforeTool` hook is created with.

<a id="interface-NextAskInput"></a>

**`NextAskInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:229` · type · ×3 files · ×5 uses

```ts
export type NextAskInput
```

`deciding`: the request ids of the asks the caller is deciding now, which it is not offered again.

<a id="interface-SESSION_METHODS"></a>

**`SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:80-88` · constant · ×3 files · ×12 uses

```ts
export const SESSION_METHODS
```

What the sessions themselves answer, in no operation group.

<a id="interface-STEP_HOOK_METHODS"></a>

**`STEP_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:245-250` · constant · ×3 files · ×8 uses

```ts
export const STEP_HOOK_METHODS
```

What `runHooks.ts` calls for `afterStep`; `nextStep` answers `null` when no step came within the long poll.

<a id="interface-BTW_METHODS"></a>

**`BTW_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:224-226` · constant · ×2 files · ×2 uses

```ts
export const BTW_METHODS
```

<a id="interface-CHECKPOINT_METHODS"></a>

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:205-209` · constant · ×2 files · ×6 uses

```ts
export const CHECKPOINT_METHODS
```

<a id="interface-COMMAND_METHODS"></a>

**`COMMAND_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:119-122` · constant · ×2 files · ×4 uses

```ts
export const COMMAND_METHODS
```

<a id="interface-CONTEXT_USAGE_METHODS"></a>

**`CONTEXT_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:130-133` · constant · ×2 files · ×4 uses

```ts
export const CONTEXT_USAGE_METHODS
```

<a id="interface-CreateSessionInput"></a>

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:64-75` · type · ×2 files · ×4 uses

```ts
export type CreateSessionInput
```

<a id="interface-DIALOG_METHODS"></a>

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:112-115` · constant · ×2 files · ×4 uses

```ts
export const DIALOG_METHODS
```

<a id="interface-FORK_METHODS"></a>

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:214-216` · constant · ×2 files · ×2 uses

```ts
export const FORK_METHODS
```

<a id="interface-IMAGE_METHODS"></a>

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:159-161` · constant · ×2 files · ×2 uses

```ts
export const IMAGE_METHODS
```

<a id="interface-INJECTED_CONTEXT_METHODS"></a>

**`INJECTED_CONTEXT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:135-137` · constant · ×2 files · ×2 uses

```ts
export const INJECTED_CONTEXT_METHODS
```

<a id="interface-ListOptions"></a>

**`ListOptions`** · `packages/harness-bridge/src/pi/wire/operations.ts:77` · type · ×2 files · ×3 uses

```ts
export type ListOptions
```

<a id="interface-MARK_METHODS"></a>

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:186-189` · constant · ×2 files · ×4 uses

```ts
export const MARK_METHODS
```

<a id="interface-MODEL_REQUEST_METHODS"></a>

**`MODEL_REQUEST_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:252-254` · constant · ×2 files · ×2 uses

```ts
export const MODEL_REQUEST_METHODS
```

<a id="interface-MODEL_SWITCH_METHODS"></a>

**`MODEL_SWITCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:126-128` · constant · ×2 files · ×2 uses

```ts
export const MODEL_SWITCH_METHODS
```

<a id="interface-MOVE_SESSION_METHODS"></a>

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:154-157` · constant · ×2 files · ×4 uses

```ts
export const MOVE_SESSION_METHODS
```

The `Engine` operation `moveSession`, without and with `readOnly`.

<a id="interface-RENAME_METHODS"></a>

**`RENAME_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:191-193` · constant · ×2 files · ×2 uses

```ts
export const RENAME_METHODS
```

<a id="interface-RESOURCE_USAGE_METHODS"></a>

**`RESOURCE_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:256-258` · constant · ×2 files · ×2 uses

```ts
export const RESOURCE_USAGE_METHODS
```

<a id="interface-RUN_USAGE_METHODS"></a>

**`RUN_USAGE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:182-184` · constant · ×2 files · ×2 uses

```ts
export const RUN_USAGE_METHODS
```

Long-polled for the `onUsage` hook.

<a id="interface-RunUsageReport"></a>

**`RunUsageReport`** · `packages/harness-bridge/src/pi/wire/operations.ts:172` · type · ×2 files · ×2 uses

```ts
export type RunUsageReport
```

The latest usage update of a session's turns.

<a id="interface-SEARCH_METHODS"></a>

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:197-199` · constant · ×2 files · ×2 uses

```ts
export const SEARCH_METHODS
```

<a id="interface-SESSION_DELETION_METHODS"></a>

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:218-220` · constant · ×2 files · ×2 uses

```ts
export const SESSION_DELETION_METHODS
```

<a id="interface-SET_AGENT_METHODS"></a>

**`SET_AGENT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:141-143` · constant · ×2 files · ×2 uses

```ts
export const SET_AGENT_METHODS
```

<a id="interface-StepAsk"></a>

**`StepAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:242` · type · ×2 files · ×4 uses

```ts
export type StepAsk
```

A step waiting for its decision.

<a id="interface-TOOL_HOOK_METHODS"></a>

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:235-239` · constant · ×2 files · ×6 uses

```ts
export const TOOL_HOOK_METHODS
```

What `runHooks.ts` calls for `beforeTool`; `nextCall` answers `null` when no call came within the long poll.

<a id="interface-TOOL_LIMIT_METHODS"></a>

**`TOOL_LIMIT_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:146-149` · constant · ×2 files · ×4 uses

```ts
export const TOOL_LIMIT_METHODS
```

`createSession` and `setAgent` of a definition with a `toolLimit`; inputs and outputs as without one.

<a id="interface-TURN_CONTROL_METHODS"></a>

**`TURN_CONTROL_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:102-110` · constant · ×2 files · ×14 uses

```ts
export const TURN_CONTROL_METHODS
```

<a id="interface-ToolCallAsk"></a>

**`ToolCallAsk`** · `packages/harness-bridge/src/pi/wire/operations.ts:232` · type · ×2 files · ×4 uses

```ts
export type ToolCallAsk
```

A call waiting for its decision.

<a id="interface-piBareCapabilities"></a>

**`piBareCapabilities`** · `packages/harness-bridge/src/pi/wire/operations.ts:298-300` · function · ×2 files · ×2 uses

```ts
export function piBareCapabilities(extraGroups: readonly OperationDeclaration[] = []): Capability[]
```

The capabilities of `pi-bare` with the built-in groups and `extraGroups`.

<a id="interface-BtwInput"></a>

**`BtwInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:222` · type · ×1 files · ×1 uses

```ts
export type BtwInput
```

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/pi/wire/operations.ts:95` · type · ×1 files · ×1 uses

```ts
export type Delivery
```

<a id="interface-ForkInput"></a>

**`ForkInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:212` · type · ×1 files · ×3 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

<a id="interface-LIFECYCLE_METHODS"></a>

**`LIFECYCLE_METHODS`** · `packages/harness-bridge/src/pi/wire/operations.ts:164-166` · constant · ×1 files · ×1 uses

```ts
export const LIFECYCLE_METHODS
```

Closes the session's Pi process when no turn runs; only tests call it.

<a id="interface-OperationDeclaration"></a>

**`OperationDeclaration`** · `packages/harness-bridge/src/pi/wire/operations.ts:260-265` · type · ×1 files · ×1 uses

```ts
export type OperationDeclaration
```

<a id="interface-RemoveTurnInput"></a>

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:203` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

<a id="interface-RewindInput"></a>

**`RewindInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:201` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

<a id="interface-RunCommandInput"></a>

**`RunCommandInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:117` · type · ×1 files · ×1 uses

```ts
export type RunCommandInput
```

<a id="interface-RunUsagePoll"></a>

**`RunUsagePoll`** · `packages/harness-bridge/src/pi/wire/operations.ts:174-179` · type · ×1 files · ×1 uses

```ts
export type RunUsagePoll
```

<a id="interface-RunUsageQuery"></a>

**`RunUsageQuery`** · `packages/harness-bridge/src/pi/wire/operations.ts:169` · type · ×1 files · ×1 uses

```ts
export type RunUsageQuery
```

`after`: the version of the last answer the caller read; without it the call answers at once.

<a id="interface-SearchInput"></a>

**`SearchInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:195` · type · ×1 files · ×2 uses

```ts
export type SearchInput
```

<a id="interface-SendInput"></a>

**`SendInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:97` · type · ×1 files · ×1 uses

```ts
export type SendInput
```

<a id="interface-SessionInput"></a>

**`SessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:53` · type · ×1 files · ×1 uses

```ts
export type SessionInput
```

<a id="interface-SetAgentInput"></a>

**`SetAgentInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:139` · type · ×1 files · ×1 uses

```ts
export type SetAgentInput
```

<a id="interface-SetModelInput"></a>

**`SetModelInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:124` · type · ×1 files · ×1 uses

```ts
export type SetModelInput
```

<a id="interface-WireImage"></a>

**`WireImage`** · `packages/harness-bridge/src/pi/wire/operations.ts:90` · type · ×1 files · ×1 uses

```ts
export type WireImage
```

<a id="interface-WireMessage"></a>

**`WireMessage`** · `packages/harness-bridge/src/pi/wire/operations.ts:93` · type · ×1 files · ×1 uses

```ts
export type WireMessage
```

A message as it crosses the wire: its text parts joined, its image parts as they are.

<a id="interface-servedMethods"></a>

**`servedMethods`** · `packages/harness-bridge/src/pi/wire/operations.ts:303-306` · function · ×1 files · ×1 uses

```ts
export function servedMethods(extraGroups: readonly OperationDeclaration[] = []): string[]
```

Every method a service with the built-in groups and `extraGroups` answers, besides the core ones.

<a id="interface-MoveSessionInput"></a>

**`MoveSessionInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:151` · type · ×0 files · ×0 uses

```ts
export type MoveSessionInput
```

<a id="interface-PendingInput"></a>

**`PendingInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:100` · type · ×0 files · ×0 uses

```ts
export type PendingInput
```

`message`: the id of a pending message.

<a id="interface-SessionPageInput"></a>

**`SessionPageInput`** · `packages/harness-bridge/src/pi/wire/operations.ts:56` · type · ×0 files · ×0 uses

```ts
export type SessionPageInput
```

A page of a session's list, by the offset cursor the service pages by.

<a id="interface-WireHarness"></a>

**`WireHarness`** · `packages/harness-bridge/src/pi/wire/operations.ts:59` · type · ×0 files · ×0 uses

```ts
export type WireHarness
```

A harness as it crosses the wire: its capabilities as an array.
