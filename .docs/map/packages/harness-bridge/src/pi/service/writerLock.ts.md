# `packages/harness-bridge/src/pi/service/writerLock.ts`

Lets only one writer at a time change a session file and refuses sessions open in another Pi.

Turns, forks, moves and deletions of one session would otherwise overlap in its file. The lock makes them wait for each other, and it checks for a Pi outside the service before each write.

Consumes:
- The decision which outside Pi process holds a session
- The modification times of session files

Provides:
- Writers of one session in call order, those of different sessions side by side
- A refusal that names the outside process and its folder

Invariants:
- The check runs once the lock is held, and anew for every writer
- A failing writer releases the lock like a succeeding one; its error reaches only its own caller

State:
- The queue of writers per session, in memory
- The modification time after each of the service's own writes, in own-writes.json in the state directory, so a restart still knows them

Facts:
- The lock is not reentrant: a writer that waits for the same session's lock inside its own write never finishes
- A writer that passes only a session id gets neither the outside check nor the record of its write
- Any modification time other than the recorded one counts as a write from outside

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/service/outsideWriters.ts`](outsideWriters.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionOnDisk`](#interface-SessionOnDisk) | type | ×1 | ×1 | A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp. | `packages/harness-bridge/src/pi/service/writerLock.ts:23` |
| [`SessionWriterLocks`](#interface-SessionWriterLocks) | class | ×1 | ×2 |  | `packages/harness-bridge/src/pi/service/writerLock.ts:25-107` |

<a id="interface-SessionOnDisk"></a>

**`SessionOnDisk`** · `packages/harness-bridge/src/pi/service/writerLock.ts:23` · type · ×1 files · ×1 uses

```ts
export type SessionOnDisk
```

A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp.

<a id="interface-SessionWriterLocks"></a>

**`SessionWriterLocks`** · `packages/harness-bridge/src/pi/service/writerLock.ts:25-107` · class · ×1 files · ×2 uses

```ts
export class SessionWriterLocks
```
