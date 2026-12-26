# `packages/harness-bridge/src/pi/service/toolHooks.ts`

Holds an agent's tool calls until a client allows or denies them.

A session created with a check before each tool is gated: an extension inside Pi stops every gated call and asks. This module keeps the waiting calls, offers them to the client that polls for them and passes the decision back.

Consumes:
- Approval requests of the tool hook extension, which arrive as specially titled input dialogs
- The end of turns and Pi processes, which end waiting calls undecided

Provides:
- A long poll for the oldest waiting call the caller is not already deciding
- Each call with the paths it would write, or unknown where that cannot be told
- The stored gate that makes every later Pi process of the session load the extension

Invariants:
- A gate stays for the session's life, across process restarts, setup changes and service restarts
- A call without a decision does not run: it waits until decided, or until its turn or process ends
- The gate is stored before the session is announced, so no session is visible ungated first

State:
- One gate file per gated session in the state directory
- Waiting calls, in memory

Facts:
- Nobody tracks which connection holds a hook: a client attaching later can decide a call its predecessor left
- Only write and edit name their paths; shell, MCP and extension tools count as unknown
- A codemode script itself counts as writing nothing, because each of its nested calls is asked for on its own
- A request that arrives without a running turn, or is unreadable, is denied
- Path expansion must follow Pi's own: home and file URLs are expanded, a leading @ is kept

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/longPoll.ts`](longPoll.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/toolHookExtension.ts`](../toolHookExtension.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/places/expandHome.ts`](../../places/expandHome.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/toolHooks.ts:68` |
| [`isToolApprovalRequest`](#interface-isToolApprovalRequest) | function | ×1 | ×1 | Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user. | `packages/harness-bridge/src/pi/service/toolHooks.ts:71-74` |
| [`readToolGate`](#interface-readToolGate) | function | ×1 | ×1 | The session's stored tool gate; `undefined` for a session created without `beforeTool`. | `packages/harness-bridge/src/pi/service/toolHooks.ts:77-80` |
| [`writeToolGate`](#interface-writeToolGate) | function | ×1 | ×1 | Writes the gate by rename, so a Pi process start reads all of it or none. | `packages/harness-bridge/src/pi/service/toolHooks.ts:87-89` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:68` · unknown · ×1 files · ×1 uses

<a id="interface-isToolApprovalRequest"></a>

**`isToolApprovalRequest`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:71-74` · function · ×1 files · ×1 uses

```ts
export function isToolApprovalRequest(live: LiveSession, event: PiRecord): boolean
```

Whether `event` of `live` is the tool hook extension asking for a decision, not a dialog for the user.

<a id="interface-readToolGate"></a>

**`readToolGate`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:77-80` · function · ×1 files · ×1 uses

```ts
export async function readToolGate(stateDir: string, id: SessionId): Promise<ToolGate | undefined>
```

The session's stored tool gate; `undefined` for a session created without `beforeTool`.

<a id="interface-writeToolGate"></a>

**`writeToolGate`** · `packages/harness-bridge/src/pi/service/toolHooks.ts:87-89` · function · ×1 files · ×1 uses

```ts
export async function writeToolGate(stateDir: string, id: SessionId, gate: ToolGate): Promise<void>
```

Writes the gate by rename, so a Pi process start reads all of it or none.
