# `packages/harness-bridge/src/pi/service/sessionDeletion.ts`

Deletes a session and what the service keeps for it, except its earlier events in the overall stream.

Consumes:
- Turn control, to interrupt a running turn first
- The shared session state, which removes the file, setup and Pi process and tells every other feature to forget the session

Provides:
- The one operation of the Pi engine that removes a session file
- A deletion event as the last event of the session, in both the session's and the overall stream

Invariants:
- The deletion event is appended last, under the writer lock, after everything else is removed

Facts:
- The running turn is interrupted before the check for an outside Pi, so a refused deletion can still have stopped a turn
- The workspace and the session's forks stay
- A second deletion waiting for the lock finds the session gone and is answered not found

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/marks.ts`](../marks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DeleteSessionInput`](#interface-DeleteSessionInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:24` |
| [`SESSION_DELETION_METHODS`](#interface-SESSION_DELETION_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:20-22` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:43` |

<a id="interface-DeleteSessionInput"></a>

**`DeleteSessionInput`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:24` · type · ×1 files · ×1 uses

```ts
export type DeleteSessionInput
```

<a id="interface-SESSION_DELETION_METHODS"></a>

**`SESSION_DELETION_METHODS`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SESSION_DELETION_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:43` · unknown · ×1 files · ×1 uses
