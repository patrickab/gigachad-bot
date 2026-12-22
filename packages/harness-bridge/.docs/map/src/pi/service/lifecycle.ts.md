# `src/pi/service/lifecycle.ts`

Closes idle Pi processes of the Pi service and recovers from a crashed Pi process or a crashed service

The operation group behind the durability rules of the Pi engine. A session's Pi process is closed after an idle time and started anew by the next turn; a crash ends the running turn failed, visibly, and a service started after its predecessor crashed ends the turns that one left running.

Consumes:
- Sessions hooks: onLiveSessionStarted, onTurnStarting, onTurnEnded, onSessionDeleted, withWriter, runningTurnOf, liveSessionOf, addNotice, conversationOf, announceSession
- LiveSession.onExit / activeTurnKey / close / pid / file
- TurnControl.dropPendingMessages
- /proc/<pid>/cmdline to recognise a leftover Pi before signalling its group

Provides:
- Service method lifecycle.closeIdleProcess {id}: closes an idle session's Pi process (test hook, conformance closeIdleProcess); conflict/running while a turn runs
- closeProcessUnlessRunning(sessions, id): the close itself under the writer lock, skipped while a turn runs; used by the idle timer, closeIdleProcess and setAgent.ts
- IDLE_PROCESS_CLOSE_MS (30 min): idle time before a Pi process is closed
- On service start: turn.ended with the stored result, an error notice and session.updated for each turn the previous service left running

Invariants:
- IDLE_PROCESS_CLOSE_MS equals Pi's CACHE_WARMING_MAX_IDLE_AGE_MS (30 min, Pi packages/ai/src/cache-warming.ts): Pi warms an idle session's prompt cache only in its living process; the resting processes' memory (150 to 200 MB each) is accepted
- A turn is recorded in running-turns.json synchronously before its marker is sent, and removed as it ends
- Recovery runs at group registration, before the service answers any client
- Idle close goes through LiveSession.close under the writer lock, so exit listeners (dialogs) run as for any exit
- A leftover Pi is signalled only when its cmdline still names the recorded session file (pid reuse guard)
- A deleted session's idle timer is cleared and its running-turns entry removed (onSessionDeleted)

State:
- <stateDir>/running-turns.json: session id -> {turn, piPid, file} of turns handed to a Pi process
- Idle timers per session in memory

Facts:
- A recorded turn whose marker never reached the file gets no turn.ended (no turn.started named it)
- Crash notices live in memory (Sessions.addNotice): a later service restart forgets them
- No Pi package is imported: the window is copied as a constant with its source named

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/files.ts`](../files.ts.md)
- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/setAgent.ts`](setAgent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`closeProcessUnlessRunning`](#interface-closeProcessUnlessRunning) | function | ×1 | ×1 | Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from the… | `src/pi/service/lifecycle.ts:153-158` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/lifecycle.ts:62` |
| [`IDLE_PROCESS_CLOSE_MS`](#interface-IDLE_PROCESS_CLOSE_MS) | constant | ×0 | ×0 | How long a session's Pi process stays open without a running turn: Pi's cache warming window… | `src/pi/service/lifecycle.ts:39` |
| [`LIFECYCLE_METHODS`](#interface-LIFECYCLE_METHODS) | constant | ×0 | ×0 |  | `src/pi/service/lifecycle.ts:32` |

<a id="interface-closeProcessUnlessRunning"></a>

**`closeProcessUnlessRunning`** · `src/pi/service/lifecycle.ts:153-158` · function · ×1 files · ×1 uses

```ts
export function closeProcessUnlessRunning(sessions: Sessions, id: SessionId): Promise<void>
```

Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from
the file and the stored setup. A turn that ends later schedules the next idle close.

<a id="interface-default"></a>

**`default`** · `src/pi/service/lifecycle.ts:62` · unknown · ×1 files · ×1 uses

<a id="interface-IDLE_PROCESS_CLOSE_MS"></a>

**`IDLE_PROCESS_CLOSE_MS`** · `src/pi/service/lifecycle.ts:39` · constant · ×0 files · ×0 uses

```ts
export const IDLE_PROCESS_CLOSE_MS
```

How long a session's Pi process stays open without a running turn: Pi's cache warming window
(`CACHE_WARMING_MAX_IDLE_AGE_MS` in Pi's packages/ai/src/cache-warming.ts), since Pi warms an idle session's prompt
cache only in its living process. The memory of resting processes (about 150 to 200 MB each) is accepted for it.

<a id="interface-LIFECYCLE_METHODS"></a>

**`LIFECYCLE_METHODS`** · `src/pi/service/lifecycle.ts:32` · constant · ×0 files · ×0 uses

```ts
export const LIFECYCLE_METHODS
```
