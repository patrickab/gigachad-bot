# `packages/harness-bridge/src/pi/service/eventLog.ts`

Stores every engine event on disk and replays them to clients from where they left off.

A client that reconnects passes the cursor of the last event it saw and gets everything after it, then live events. The log survives service restarts, so no event is lost to a client that was away.

Consumes:
- Events appended by the service's session code
- A directory inside the service's state directory

Provides:
- Subscriptions to one session's events, or to the summaries, deletions and dialogs of all sessions
- Replay from a cursor and live delivery without a gap or a duplicate, since the switch is one synchronous step
- A distinction between a cursor that cannot be read or names another scope (invalid) and one of another log (expired)

Invariants:
- Sequence numbers are reserved in blocks on disk before use, so a crash leaves gaps but never reuses a number
- A session's deletion is its last event: nothing may be appended for that session afterwards
- Records are appended in sequence order
- The kinds of the all-sessions scope are those the engine contract names; a change to them needs a raise of the protocol version

State:
- In the events directory: the log's random id, the reserved sequence number, one file per session and one for all sessions
- Current subscribers, in memory

Facts:
- A record torn by a crash is skipped on reading, and the next append starts on a fresh line
- A deletion is stored only in the all-sessions file and removes the session's own file, so replaying a deleted session's scope gives nothing
- A dialog open when the service ends has no end event in the log, since open dialogs live in the service's memory
- Steps of a growing item are replayed one by one, not merged
- Replay reads the scope's whole file into memory and appends are synchronous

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
| [`EventScope`](#interface-EventScope) | type | ×2 | ×4 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:33` |
| [`EventLog`](#interface-EventLog) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:47-161` |
| [`LoggedEvent`](#interface-LoggedEvent) | type | ×1 | ×1 | An event as session code appends it: the log gives it its cursor. | `packages/harness-bridge/src/pi/service/eventLog.ts:37` |

<a id="interface-EventScope"></a>

**`EventScope`** · `packages/harness-bridge/src/pi/service/eventLog.ts:33` · type · ×2 files · ×4 uses

```ts
export type EventScope
```

<a id="interface-EventLog"></a>

**`EventLog`** · `packages/harness-bridge/src/pi/service/eventLog.ts:47-161` · class · ×1 files · ×2 uses

```ts
export class EventLog
```

<a id="interface-LoggedEvent"></a>

**`LoggedEvent`** · `packages/harness-bridge/src/pi/service/eventLog.ts:37` · type · ×1 files · ×1 uses

```ts
export type LoggedEvent
```

An event as session code appends it: the log gives it its cursor.
