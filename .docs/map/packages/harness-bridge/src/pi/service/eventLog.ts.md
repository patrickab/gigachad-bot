# `packages/harness-bridge/src/pi/service/eventLog.ts`

Keeps the engine's events on disk and delivers them to clients, replaying from where they left off.

A client that reconnects passes the cursor of the last event it saw and gets everything logged after it, then new events as they come. A client that subscribes to a session without a cursor, such as another device or a reloaded page, gets no replay but the items of the message still being written and the dialogs still waiting for an answer. Events reach subscribers at once and are written to disk in the background, so a disk that is slow to write does not hold up the service's clients. The log survives service restarts, though a session's long idle log can be removed at a service start; live events, which tell what a session does right now, are never stored.

Consumes:
- Events appended, and live events published, by the service's session code
- The items of each message still being written, handed over by the session code in the same step as the appends that announce them
- A directory inside the service's state directory
- The server's call at the service's start that removes idle session logs, and its wait for all writes at its stop

Provides:
- Subscriptions to one session's events, or to the summaries, deletions and dialogs of all sessions
- Replay from a cursor and live delivery without a gap or a duplicate, since the switch is one synchronous step; events not written yet are replayed from memory
- To an appender, whether the session's file holds the event, once its write is over
- A wait until the writes of everything appended so far are over
- The cursor of now, from which a later subscription misses nothing appended after it was taken
- The live values standing now, given to a session subscription right after its replay, also without a cursor
- The unfinished items of a session as `item.updated`, then after the live values its open dialogs, both only to a session subscription without a cursor
- A distinction between a cursor that cannot be read or names another scope (invalid) and one of another log or from before a removal (expired)
- Removal of session files not written to for 7 days

Invariants:
- Sequence numbers are reserved in blocks on disk before use, so a crash leaves gaps but never reuses a number
- A session's deletion is its last event: nothing may be appended for that session afterwards
- Each file is written one batch after the other in sequence order; a replay relies on the order to stop reading early, so removal deletes whole files and never rewrites one
- The highest removed sequence is written before the files are removed
- A live value is replaced by the next of its kind, tool output per call, and ends with a null value
- A dialog counts as open from its appended `dialog.requested` until its appended `dialog.ended`

State:
- In the events directory: the log's random id, the reserved sequence number, one file per session and one for all sessions
- `removed-up-to`: the highest sequence removed
- Per file, the lines being written and those waiting, in memory
- Current subscribers, standing live values, unfinished items and open dialogs, in memory

Facts:
- A failed write is only logged: live subscribers had the events, later replays miss them
- A killed process loses the events not written yet
- A block holds a million numbers unless `open` is given another size; the next one is reserved in the background once half is used, and if that write fails until the block is used up, appending throws
- A session cursor at or below the highest removed sequence is expired, whichever session's file was removed, unless it is the cursor of now
- All-scope cursors are not expired by removal: the all-sessions file is never shortened
- An idle file that holds no record, as after a crash tore its first one, is removed too
- Idleness is judged by the file's modification time
- Item, turn and live events are not in the all-sessions scope
- Open dialogs and unfinished items are not rebuilt from the files, so a service restart forgets them
- A subscription to the all-sessions scope gets no open dialogs
- Unfinished items, open dialogs and live events given at a subscription carry the cursor of the last appended event
- A torn record is skipped on reading, and the next write after a restart or a failed write starts on a fresh line
- A deletion is stored only in the all-sessions file and removes the session's own file, so replaying a deleted session's scope gives nothing
- Steps of a growing item, `item.appended` included, are replayed one by one, not merged
- Replay reads the scope's file synchronously from its end in doubling blocks until one holds a record at or before the cursor; the cursor of the last event reads no file
- A sequence file whose content is no whole number of at least 0 makes opening the log fail; an empty one counts as 0

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../../files.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](../wire/protocol.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EventLog`](#interface-EventLog) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:69-280` |
| [`LoggedEvent`](#interface-LoggedEvent) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:42` |
| [`FIRST_TAIL_BLOCK_BYTES`](#interface-FIRST_TAIL_BLOCK_BYTES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/eventLog.ts:58` |

<a id="interface-EventLog"></a>

**`EventLog`** · `packages/harness-bridge/src/pi/service/eventLog.ts:69-280` · class · ×1 files · ×2 uses

```ts
export class EventLog
```

<a id="interface-LoggedEvent"></a>

**`LoggedEvent`** · `packages/harness-bridge/src/pi/service/eventLog.ts:42` · type · ×1 files · ×1 uses

```ts
export type LoggedEvent
```

<a id="interface-FIRST_TAIL_BLOCK_BYTES"></a>

**`FIRST_TAIL_BLOCK_BYTES`** · `packages/harness-bridge/src/pi/service/eventLog.ts:58` · constant · ×0 files · ×0 uses

```ts
export const FIRST_TAIL_BLOCK_BYTES
```
