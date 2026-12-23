# `packages/harness-bridge/src/pi/service/toolHooks.ts`

Pi service operation group for beforeTool: stores gated sessions and holds the tool calls their Pi processes wait on.

A gated session's gate is stored under the state dir for its life; the extension's approval dialog becomes a waiting call that clients long-poll (next) and answer (decide). Also computes the contract's writes of a call.

Consumes:
- pi/toolHookExtension.ts constants
- LiveSession events, Sessions
- isPlainObject from src/values.ts

Provides:
- TOOL_HOOK_METHODS and input types
- readToolGate, writeToolGate, isToolApprovalRequest
- operation group registration

Invariants:
- A call ends undecided, tool not run, when its turn ends or its Pi process exits
- Gate files are written by rename

State:
- Waiting calls in service memory only; gate files in <stateDir>/tool-gates/<id>.json

Facts:
- Has its own PATH_WRITING_TOOLS and writesOf (the contract's writes of a call)

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/toolHookExtension.ts`](../toolHookExtension.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/runHooks.ts`](../runHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInput`](#interface-DecideInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/toolHooks.ts:64` |
| [`IsGatedInput`](#interface-IsGatedInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/toolHooks.ts:56` |
| [`NextCall`](#interface-NextCall) | type | ×1 | ×1 | A call waiting for its decision; `null` when none came within the long poll. | `packages/harness-bridge/src/pi/service/toolHooks.ts:62` |
| [`NextCallInput`](#interface-NextCallInput) | type | ×1 | ×1 | `deciding`: the request ids of the calls the caller is deciding now, which it is not offered again. | `packages/harness-bridge/src/pi/service/toolHooks.ts:59` |
| [`TOOL_HOOK_METHODS`](#interface-TOOL_HOOK_METHODS) | constant | ×1 | ×3 | The service methods `runHooks.ts` calls for `beforeTool`. | `packages/harness-bridge/src/pi/service/toolHooks.ts:50-54` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/toolHooks.ts:86` |
| [`isToolApprovalRequest`](#interface-isToolApprovalRequest) | function | ×1 | ×1 | Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user. | `packages/harness-bridge/src/pi/service/toolHooks.ts:89-92` |
| [`readToolGate`](#interface-readToolGate) | function | ×1 | ×1 | The session's stored tool gate; `undefined` for a session created without `beforeTool`. | `packages/harness-bridge/src/pi/service/toolHooks.ts:95-98` |
| [`writeToolGate`](#interface-writeToolGate) | function | ×1 | ×1 | Writes the gate by rename, so a Pi process start reads all of it or none. | `packages/harness-bridge/src/pi/service/toolHooks.ts:105-107` |

<a id="interface-DecideInput"></a>

**`DecideInput`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:64` · type · ×1 files · ×1 uses

```ts
export type DecideInput
```

<a id="interface-IsGatedInput"></a>

**`IsGatedInput`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:56` · type · ×1 files · ×1 uses

```ts
export type IsGatedInput
```

<a id="interface-NextCall"></a>

**`NextCall`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:62` · type · ×1 files · ×1 uses

```ts
export type NextCall
```

A call waiting for its decision; `null` when none came within the long poll.

<a id="interface-NextCallInput"></a>

**`NextCallInput`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:59` · type · ×1 files · ×1 uses

```ts
export type NextCallInput
```

`deciding`: the request ids of the calls the caller is deciding now, which it is not offered again.

<a id="interface-TOOL_HOOK_METHODS"></a>

**`TOOL_HOOK_METHODS`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:50-54` · constant · ×1 files · ×3 uses

```ts
export const TOOL_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `beforeTool`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:86` · unknown · ×1 files · ×1 uses

<a id="interface-isToolApprovalRequest"></a>

**`isToolApprovalRequest`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:89-92` · function · ×1 files · ×1 uses

```ts
export function isToolApprovalRequest(live: LiveSession, event: PiRecord): boolean
```

Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user.

<a id="interface-readToolGate"></a>

**`readToolGate`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:95-98` · function · ×1 files · ×1 uses

```ts
export async function readToolGate(stateDir: string, id: SessionId): Promise<ToolGate | undefined>
```

The session's stored tool gate; `undefined` for a session created without `beforeTool`.

<a id="interface-writeToolGate"></a>

**`writeToolGate`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:105-107` · function · ×1 files · ×1 uses

```ts
export async function writeToolGate(stateDir: string, id: SessionId, gate: ToolGate): Promise<void>
```

Writes the gate by rename, so a Pi process start reads all of it or none.
