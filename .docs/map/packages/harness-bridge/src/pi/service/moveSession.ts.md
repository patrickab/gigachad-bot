# `packages/harness-bridge/src/pi/service/moveSession.ts`

Moves an idle session to another working folder, writable or read-only.

Pi takes a session's working folder only from the first line of its session file, so the move rewrites that line and leaves the conversation as it is. The mark that the session may only read the folder stands in the same line.

Consumes:
- The session file's header line and the session's writer lock

Provides:
- The session's summary with its new workspace and read-only mark, announced

Invariants:
- The session's Pi process is closed before the rewrite: it would keep the old folder and append to the replaced file
- The file is replaced by rename, so a crash leaves the old or the new one whole, and never a folder without its mark
- A running turn refuses the move, checked before and again inside the lock

Facts:
- A read-only move is a service method of its own, so the engine's client rejects it `outdated` while an older service that lacks the method still runs, instead of that service ignoring the option and leaving the session writable
- A move without the option clears the mark, also when the folder stays the same
- The file stays at its old path although Pi names folders after workspaces: forks refer to their parent by that path

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MOVE_SESSION_METHODS`](#interface-MOVE_SESSION_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operation `moveSession`, without and with `readOnly`. | `packages/harness-bridge/src/pi/service/moveSession.ts:26-29` |
| [`MoveSessionInput`](#interface-MoveSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/moveSession.ts:31` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/moveSession.ts:46` |

<a id="interface-MOVE_SESSION_METHODS"></a>

**`MOVE_SESSION_METHODS`** · `packages/harness-bridge/src/pi/service/moveSession.ts:26-29` · constant · ×1 files · ×2 uses

```ts
export const MOVE_SESSION_METHODS
```

The service methods of the `Engine` operation `moveSession`, without and with `readOnly`.

<a id="interface-MoveSessionInput"></a>

**`MoveSessionInput`** · `packages/harness-bridge/src/pi/service/moveSession.ts:31` · type · ×1 files · ×1 uses

```ts
export type MoveSessionInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/moveSession.ts:46` · unknown · ×1 files · ×1 uses
