# `packages/harness-bridge/src/pi/service/eventLog.ts`

Stores the engine's events on disk and delivers them to clients, replaying from where they left off.

A client that reconnects passes the cursor of the last event it saw and gets everything stored after it, then new events as they come. A client that subscribes to a session without a cursor, such as another device or a reloaded page, gets no replay but the dialogs still waiting for an answer. The log survives service restarts; live events, which tell what a session does right now, are never stored.

Consumes:
- Events appended, and live events published, by the service's session code
- A directory inside the service's state directory

Provides:
- Subscriptions to one session's events, or to the summaries, deletions and dialogs of all sessions
- Replay from a cursor and live delivery without a gap or a duplicate, since the switch is one synchronous step
- The cursor of now, from which a later subscription misses nothing appended after it was taken
- The live values standing now, given to a session subscription right after its replay, also without a cursor
- The open dialogs of a session, given to a session subscription without a cursor after the live values
- A distinction between a cursor that cannot be read or names another scope (invalid) and one of another log (expired)

Invariants:
- Sequence numbers are reserved in blocks on disk before use, so a crash leaves gaps but never reuses a number
- A session's deletion is its last event: nothing may be appended for that session afterwards
- Records are appended in sequence order
- A live value is replaced by the next of its kind, tool output per call, and ends with a null value
- A dialog counts as open from its appended `dialog.requested` until its appended `dialog.ended`

State:
- In the events directory: the log's random id, the reserved sequence number, one file per session and one for all sessions
- Current subscribers, standing live values and open dialogs, in memory

Facts:
- Item, turn and live events are not in the all-sessions scope
- Open dialogs are not rebuilt from the files, so a service restart forgets them
- A subscription to the all-sessions scope gets no open dialogs
- Replayed dialogs and live events carry the cursor of the last stored event, so resuming from it skips nothing stored
- A record torn by a crash is skipped on reading, and the next append starts on a fresh line
- A deletion is stored only in the all-sessions file and removes the session's own file, so replaying a deleted session's scope gives nothing
- Steps of a growing item are replayed one by one, not merged
- Replay reads the scope's whole file into memory, except from the cursor of the last event, which reads no file; appends are synchronous
- A sequence file whose content is no whole number of at least 0 makes opening the log fail; an empty one counts as 0

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/protocol.ts`](protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EventScope`](#interface-EventScope) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:38` |
| [`EventLog`](#interface-EventLog) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:63-223` |
| [`LoggedEvent`](#interface-LoggedEvent) | type | ×1 | ×1 | An event as session code appends it: the log gives it its cursor. | `packages/harness-bridge/src/pi/service/eventLog.ts:43` |

<a id="interface-EventScope"></a>

**`EventScope`** · `packages/harness-bridge/src/pi/service/eventLog.ts:38` · type · ×2 files · ×4 uses

```ts
export type EventScope
```

<a id="interface-EventLog"></a>

**`EventLog`** · `packages/harness-bridge/src/pi/service/eventLog.ts:63-223` · class · ×1 files · ×2 uses

```ts
export class EventLog
```

<a id="interface-LoggedEvent"></a>

**`LoggedEvent`** · `packages/harness-bridge/src/pi/service/eventLog.ts:43` · type · ×1 files · ×1 uses

```ts
export type LoggedEvent
```

An event as session code appends it: the log gives it its cursor.
