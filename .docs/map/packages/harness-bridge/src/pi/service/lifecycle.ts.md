# `packages/harness-bridge/src/pi/service/lifecycle.ts`

Closes Pi processes that sit idle and cleans up after a crash of a Pi process or of the service.

A session's conversation lives in its file, so its Pi process can be closed at any time between turns and the next turn starts a new one. After a crash this module makes sure the turns that were running get a recorded end, so nobody waits for them forever.

Consumes:
- Turn start, turn end, process start and process exit hooks of the shared session state
- Linux process information, to recognise a Pi process a dead service left behind

Provides:
- Closing of a Pi process 30 minutes after it started or its last turn ended, and on demand unless a turn runs
- After a service crash: for each recorded turn an empty pending list, then, when the file names the turn, its end with the result the file holds or else failed, and an error notice saying that unread messages were lost
- After a Pi crash during a turn: the pending messages dropped and an error notice, before the live session ends the turn; a Pi the live session ended because its turn did not stop counts as no crash
- The close of an unneeded process that changing a session's setup also uses

Invariants:
- A turn the service starts is written to the running-turns file before its marker reaches Pi, and removed as it ends
- Turns of a stopped service are ended before any client is answered
- The closes started here run only under the session's writer lock and only when no turn runs

State:
- The running turns with their Pi process ids and session files, in running-turns.json in the state directory
- One idle timer per session, in memory

Facts:
- The 30 minutes equal Pi's cache warming window: Pi keeps an idle session's prompt cache warm only in a living process
- A leftover process is killed only when its command line still names the session file, so a reused process id is left alone
- A turn whose marker never reached the file gets no end event, because no start event named it
- A run Pi started by itself is recorded only once its marker was read
- The recovery signals the whole process group, first to terminate, then to kill after a second
- After a service crash nothing tells which messages waited, since they lived in the dead service's memory; a crash while no turn is recorded, such as before the next turn reached its Pi process, announces nothing

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/setAgent.ts`](setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`closeProcessUnlessRunning`](#interface-closeProcessUnlessRunning) | function | ×1 | ×1 | Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from the… | `packages/harness-bridge/src/pi/service/lifecycle.ts:158-163` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/lifecycle.ts:65` |
| [`IDLE_PROCESS_CLOSE_MS`](#interface-IDLE_PROCESS_CLOSE_MS) | constant | ×0 | ×0 | How long a session's Pi process stays open without a running turn: Pi's cache warming window… | `packages/harness-bridge/src/pi/service/lifecycle.ts:42` |
| [`LIFECYCLE_METHODS`](#interface-LIFECYCLE_METHODS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/lifecycle.ts:35` |

<a id="interface-closeProcessUnlessRunning"></a>

**`closeProcessUnlessRunning`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:158-163` · function · ×1 files · ×1 uses

```ts
export function closeProcessUnlessRunning(sessions: Sessions, id: SessionId): Promise<void>
```

Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from
the file and the stored setup. A turn that ends later schedules the next idle close.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:65` · unknown · ×1 files · ×1 uses

<a id="interface-IDLE_PROCESS_CLOSE_MS"></a>

**`IDLE_PROCESS_CLOSE_MS`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:42` · constant · ×0 files · ×0 uses

```ts
export const IDLE_PROCESS_CLOSE_MS
```

How long a session's Pi process stays open without a running turn: Pi's cache warming window
(`CACHE_WARMING_MAX_IDLE_AGE_MS` in Pi's packages/ai/src/cache-warming.ts), since Pi warms an idle session's prompt
cache only in its living process. The memory of resting processes (about 150 to 200 MB each) is accepted for it.

<a id="interface-LIFECYCLE_METHODS"></a>

**`LIFECYCLE_METHODS`** · `packages/harness-bridge/src/pi/service/lifecycle.ts:35` · constant · ×0 files · ×0 uses

```ts
export const LIFECYCLE_METHODS
```
