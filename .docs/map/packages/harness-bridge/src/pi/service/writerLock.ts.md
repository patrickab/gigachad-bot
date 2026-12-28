# `packages/harness-bridge/src/pi/service/writerLock.ts`

Makes those who write a session file under its lock take turns and refuses sessions open in another Pi.

Turns, moves and deletions of one session would otherwise overlap in its file. The lock makes those who take it wait for each other, a fork too unless a turn runs here, and it checks for a Pi outside the service before each write that names the session on disk.

Consumes:
- The decision which outside Pi process holds a session
- The modification times of session files

Provides:
- Writers of one session in call order, those of different sessions side by side
- A refusal that names the outside process and its folder
- The same outside check without taking the lock, for a caller that must not wait for a running turn
- The record of the service's own writes, also for what Pi writes by itself (a run it started, or an idle append), which is not checked because it is already under way
- For such a writer, an optional veto of the record when another writer wrote the file too

Invariants:
- The check runs once the lock is held, and anew for every writer that names the session on disk
- A failing writer releases the lock like a succeeding one; its error reaches only its own caller

State:
- The queue of writers per session, in memory
- The modification time after each recorded write, in own-writes.json in the state directory, so a restart still knows them

Facts:
- The lock is not reentrant: a writer that waits for the same session's lock inside its own write never finishes
- A writer that passes only a session id gets neither the outside check nor the record of its write
- Any modification time other than the recorded one counts as a write from outside, unless the caller's session tells itself whether another writer wrote the file, as needed while a turn's writes are not recorded yet
- The record holds only the file's last change: recording after a write that was not checked also covers an earlier outside write, unless the writer's veto catches it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/service/outsideWriters.ts`](outsideWriters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](sessionDeletion.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionOnDisk`](#interface-SessionOnDisk) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/writerLock.ts:11-17` |
| [`SessionWriterLocks`](#interface-SessionWriterLocks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/writerLock.ts:29-109` |
| [`WriterTarget`](#interface-WriterTarget) | type | ×1 | ×1 | Only a `SessionOnDisk` is checked for an outside Pi; a bare id leaves no own-write record. | `packages/harness-bridge/src/pi/service/writerLock.ts:27` |
| [`RunUnderWay`](#interface-RunUnderWay) | type | ×0 | ×0 | A session whose Pi is writing its file by itself: too late to refuse, so no check runs. | `packages/harness-bridge/src/pi/service/writerLock.ts:20-24` |

<a id="interface-SessionOnDisk"></a>

**`SessionOnDisk`** · `packages/harness-bridge/src/pi/service/writerLock.ts:11-17` · type · ×2 files · ×2 uses

```ts
export type SessionOnDisk
```

<a id="interface-SessionWriterLocks"></a>

**`SessionWriterLocks`** · `packages/harness-bridge/src/pi/service/writerLock.ts:29-109` · class · ×1 files · ×2 uses

```ts
export class SessionWriterLocks
```

<a id="interface-WriterTarget"></a>

**`WriterTarget`** · `packages/harness-bridge/src/pi/service/writerLock.ts:27` · type · ×1 files · ×1 uses

```ts
export type WriterTarget
```

Only a `SessionOnDisk` is checked for an outside Pi; a bare id leaves no own-write record.

<a id="interface-RunUnderWay"></a>

**`RunUnderWay`** · `packages/harness-bridge/src/pi/service/writerLock.ts:20-24` · type · ×0 files · ×0 uses

```ts
export type RunUnderWay
```

A session whose Pi is writing its file by itself: too late to refuse, so no check runs.
