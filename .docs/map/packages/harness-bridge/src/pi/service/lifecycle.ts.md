# `packages/harness-bridge/src/pi/service/lifecycle.ts`

Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service.

A session's conversation lives in its file, so its Pi process can be closed at any time between turns and the next turn starts a new one. After a crash this module makes sure the turns that were running get a recorded end, so nobody waits for them forever.

Consumes:
- Turn start, turn end, process start and process exit hooks of the shared session state, with whether a turn's end event was stored
- Linux process information, to recognise a Pi process a dead service left behind

Provides:
- Closing of a Pi process 30 minutes after it started or its last turn ended, unless a turn runs
- After a service crash: for each recorded turn of a session that still exists an empty pending list, then, when the file names the turn, its end with the result the file holds or else failed
- With that end an error notice saying that unread messages were lost, unless the stored result is completed or interrupted
- After a Pi crash during a turn: the pending messages dropped and an error notice, before the live session ends the turn; a Pi the live session ended because its turn did not stop counts as no crash
- The close of an unneeded process that changing a session's setup also uses

Invariants:
- A turn the service starts is on disk in the running-turns file before its marker reaches Pi: the turn waits for that write
- A turn leaves that file only once its end event is stored, or when it has none; a turn whose end was not stored is ended again by the next service
- Recovery appends no event to a deleted session, only takes its turn off the file: `session.deleted` must stay its last event, and a later one would recreate its log
- Turns of a stopped service are ended before any client is answered
- The closes started here run only under the session's writer lock and only when no turn runs

State:
- The turns whose end is not stored yet, by turn id, with their Pi process ids and session files, in running-turns.json in the state directory
- One idle timer per session, in memory

Facts:
- The 30 minutes equal Pi's cache warming window: Pi keeps an idle session's prompt cache warm only in a living process
- No notice for a turn that had completed: it would make the user send it again. A stored failure still gets one, since the file holds it already while Pi waits to retry, with messages queued behind it
- A session can have several turns on record while earlier ends are still being written; a file an earlier version wrote by session is still read
- The file is written in the background and changes made before a write begins share it; the service's stop waits for the pending removals
- A leftover process is killed only when its command line still names the session file, so a reused process id is left alone; recovery does this for a deleted session's record too
- A turn whose marker never reached the file gets no end event, because no start event named it
- A run Pi started by itself is recorded only once its marker was read, and does not wait for the write
- The recovery signals the whole process group, first to terminate, then to kill after a second
- After a service crash nothing tells which messages waited, since they lived in the dead service's memory; a crash while no turn is recorded, such as before the next turn reached its Pi process, announces nothing

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`closeProcessUnlessRunning`](#interface-closeProcessUnlessRunning) | function | ×1 | ×1 | Takes the session's writer lock; the next turn starts a new process. | `packages/harness-bridge/src/pi/service/lifecycle.ts:139-147` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/lifecycle.ts:38` |
| [`IDLE_PROCESS_CLOSE_MS`](#interface-IDLE_PROCESS_CLOSE_MS) | constant | ×0 | ×0 | Pi's `CACHE_WARMING_MAX_IDLE_AGE_MS`: it warms an idle session's prompt cache only while its process lives. | `packages/harness-bridge/src/pi/service/lifecycle.ts:20` |

<a id="interface-closeProcessUnlessRunning"></a>

**`closeProcessUnlessRunning`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:139-147` · function · ×1 files · ×1 uses

```ts
export function closeProcessUnlessRunning(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  id: SessionId,
): Promise<void>
```

Takes the session's writer lock; the next turn starts a new process.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:38` · unknown · ×1 files · ×1 uses

<a id="interface-IDLE_PROCESS_CLOSE_MS"></a>

**`IDLE_PROCESS_CLOSE_MS`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:20` · constant · ×0 files · ×0 uses

```ts
export const IDLE_PROCESS_CLOSE_MS
```

Pi's `CACHE_WARMING_MAX_IDLE_AGE_MS`: it warms an idle session's prompt cache only while its process lives.
