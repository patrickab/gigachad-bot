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
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:34` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:34` · unknown · ×1 files · ×1 uses
