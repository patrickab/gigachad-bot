# `src/pi/service/writerLock.ts`

Per-session in-service queue that serialises every write to a session file and checks for an outside Pi holding it.

withWriter(session, write) runs writers of one session one after another and different sessions side by side. Given a session on disk it first reads /proc (outsideWriters.ts) and refuses conflict/open_elsewhere, then after the write records the file's mtime as an own write (JSON file own-writes.json in stateDir, rename-atomic) so a later mtime marks another writer.

Consumes:
- outsideWriters.ts listProcesses/outsideWriterOf
- CatalogueEntry (id, file, workspace, createdAt)

Provides:
- SessionWriterLocks.withWriter

Invariants:
- Not a file lock: it only orders writers inside this service process; nothing stops a second process appending (Pi's SessionManager does not lock either)
- A failing writer releases the lock; failure reaches only its caller
- A bare session id (file not written yet) skips the outside check
- The service's own Pi children never count as outside writers

State:
- lastWriterDone promise map in memory
- <stateDir>/own-writes.json: file -> mtimeMs of the service's last write

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/files.ts`](../files.ts.md)
- [`src/pi/service/outsideWriters.ts`](outsideWriters.ts.md)

## Imported by

- [`src/pi/service/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionOnDisk`](#interface-SessionOnDisk) | type | ×1 | ×1 | A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp. | `src/pi/service/writerLock.ts:23` |
| [`SessionWriterLocks`](#interface-SessionWriterLocks) | class | ×1 | ×2 |  | `src/pi/service/writerLock.ts:25-107` |

<a id="interface-SessionOnDisk"></a>

**`SessionOnDisk`** · `src/pi/service/writerLock.ts:23` · type · ×1 files · ×1 uses

```ts
export type SessionOnDisk
```

A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp.

<a id="interface-SessionWriterLocks"></a>

**`SessionWriterLocks`** · `src/pi/service/writerLock.ts:25-107` · class · ×1 files · ×2 uses

```ts
export class SessionWriterLocks
```
