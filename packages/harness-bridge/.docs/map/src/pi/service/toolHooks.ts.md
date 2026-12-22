# `src/pi/service/toolHooks.ts`

Service group for beforeTool: stores a session's tool gate and holds the tool calls Pi waits on until a client decides.

Takes the extension's approval dialog off the dialog path (isToolApprovalRequest) and keeps it as a waiting call in memory; clients long-poll `next` and answer with `decide`, which becomes the dialog's value.

Consumes:
- Pi extension_ui_request events of gated LiveSessions
- toolHookExtension.ts constants and ToolApprovalRequest (incl. parentToolCallId)
- sessions.ts turn-end and deletion callbacks

Provides:
- TOOL_HOOK_METHODS (isGated, next, decide)
- readToolGate, writeToolGate (<stateDir>/tool-gates/<id>.json, by rename)
- isToolApprovalRequest

Invariants:
- a call ends undecided, tool not run, when its turn ends (Pi is sent cancelled) or its Pi process exits
- a call waits until some connection decides it; nobody tracks who holds the hook
- `writes`: write/edit path as Pi expands it (`~`, `~/`, `file://` URL; `@` kept as written), a relative path resolved against the workspace; read-only built-ins and the codemode call itself []; everything else "unknown"; a malformed `file://` URL gives "unknown"
- ToolCallRequest.parentCallId is set exactly when the extension's request carries parentToolCallId (a codemode script's nested call)
- `~` expands with the service process's home directory, so it matches Pi only while both run with the same HOME

State:
- waitingCalls map in memory; gate file per gated session in stateDir

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/files.ts`](../files.ts.md)
- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/launch.ts`](../launch.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/toolHookExtension.ts`](../toolHookExtension.ts.md)

## Imported by

- [`src/pi/runHooks.ts`](../runHooks.ts.md)
- [`src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecideInput`](#interface-DecideInput) | type | ×1 | ×1 |  | `src/pi/service/toolHooks.ts:63` |
| [`IsGatedInput`](#interface-IsGatedInput) | type | ×1 | ×1 |  | `src/pi/service/toolHooks.ts:55` |
| [`NextCall`](#interface-NextCall) | type | ×1 | ×1 | A call waiting for its decision; `null` when none came within the long poll. | `src/pi/service/toolHooks.ts:61` |
| [`NextCallInput`](#interface-NextCallInput) | type | ×1 | ×1 | `deciding`: the request ids of the calls the caller is deciding now, which it is not offered again. | `src/pi/service/toolHooks.ts:58` |
| [`TOOL_HOOK_METHODS`](#interface-TOOL_HOOK_METHODS) | constant | ×1 | ×3 | The service methods `runHooks.ts` calls for `beforeTool`. | `src/pi/service/toolHooks.ts:49-53` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/toolHooks.ts:85` |
| [`isToolApprovalRequest`](#interface-isToolApprovalRequest) | function | ×1 | ×1 | Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user. | `src/pi/service/toolHooks.ts:88-91` |
| [`readToolGate`](#interface-readToolGate) | function | ×1 | ×1 | The session's stored tool gate; `undefined` for a session created without `beforeTool`. | `src/pi/service/toolHooks.ts:94-97` |
| [`writeToolGate`](#interface-writeToolGate) | function | ×1 | ×1 | Writes the gate by rename, so a Pi process start reads all of it or none. | `src/pi/service/toolHooks.ts:104-106` |

<a id="interface-DecideInput"></a>

**`DecideInput`** · `src/pi/service/toolHooks.ts:63` · type · ×1 files · ×1 uses

```ts
export type DecideInput
```

<a id="interface-IsGatedInput"></a>

**`IsGatedInput`** · `src/pi/service/toolHooks.ts:55` · type · ×1 files · ×1 uses

```ts
export type IsGatedInput
```

<a id="interface-NextCall"></a>

**`NextCall`** · `src/pi/service/toolHooks.ts:61` · type · ×1 files · ×1 uses

```ts
export type NextCall
```

A call waiting for its decision; `null` when none came within the long poll.

<a id="interface-NextCallInput"></a>

**`NextCallInput`** · `src/pi/service/toolHooks.ts:58` · type · ×1 files · ×1 uses

```ts
export type NextCallInput
```

`deciding`: the request ids of the calls the caller is deciding now, which it is not offered again.

<a id="interface-TOOL_HOOK_METHODS"></a>

**`TOOL_HOOK_METHODS`** · `src/pi/service/toolHooks.ts:49-53` · constant · ×1 files · ×3 uses

```ts
export const TOOL_HOOK_METHODS
```

The service methods `runHooks.ts` calls for `beforeTool`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/toolHooks.ts:85` · unknown · ×1 files · ×1 uses

<a id="interface-isToolApprovalRequest"></a>

**`isToolApprovalRequest`** · `src/pi/service/toolHooks.ts:88-91` · function · ×1 files · ×1 uses

```ts
export function isToolApprovalRequest(live: LiveSession, event: PiRecord): boolean
```

Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user.

<a id="interface-readToolGate"></a>

**`readToolGate`** · `src/pi/service/toolHooks.ts:94-97` · function · ×1 files · ×1 uses

```ts
export async function readToolGate(stateDir: string, id: SessionId): Promise<ToolGate | undefined>
```

The session's stored tool gate; `undefined` for a session created without `beforeTool`.

<a id="interface-writeToolGate"></a>

**`writeToolGate`** · `src/pi/service/toolHooks.ts:104-106` · function · ×1 files · ×1 uses

```ts
export async function writeToolGate(stateDir: string, id: SessionId, gate: ToolGate): Promise<void>
```

Writes the gate by rename, so a Pi process start reads all of it or none.
