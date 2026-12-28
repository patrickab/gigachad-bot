# `packages/harness-bridge/src/pi/service/sessionDeletion.ts`

Deletes a session and what the service keeps for it, or only answers whether that deletion would be refused.

Consumes:
- Turn control, to interrupt a running turn first
- The shared session state, which removes the file, setup and Pi process, tells every other feature to forget the session and asks its live Pi about outside writes
- The service's check for a Pi outside it that holds a session

Provides:
- The one operation of the Pi engine that removes a session file
- A refusal `conflict` / `open_elsewhere` for a session held by an outside Pi, which leaves its running turn and pending messages untouched
- A check of that refusal that interrupts and changes nothing
- A deletion event as the last event of the session, in both the session's and the overall stream

Invariants:
- The check for an outside Pi runs before the running turn is interrupted, and again under the writer lock
- The deletion event is appended last, under the writer lock, after everything else is removed

Facts:
- A Pi that opens the session while the turn is being interrupted gets the deletion refused: the turn has ended, the file stays
- The check is no reservation: a deletion after a passing check can still be refused
- The check during a running turn asks the session's own Pi whether another writer wrote the file, since the turn's own writes are not recorded yet
- The workspace and the session's forks stay
- A second deletion waiting for the lock finds the session gone and is answered not found

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/marks.ts`](../marks.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](writerLock.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sessionDeletion.ts:33` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/sessionDeletion.ts:33` · unknown · ×1 files · ×1 uses
