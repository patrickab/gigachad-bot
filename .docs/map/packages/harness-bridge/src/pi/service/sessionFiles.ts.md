# `packages/harness-bridge/src/pi/service/sessionFiles.ts`

Caches parsed session files so that long conversations are not read from disk again each time.

Session files can grow to tens of megabytes and many features need their entries. This cache reads only what was appended since the last look and gives every caller the same parsed content.

Consumes:
- File size, modification time and inode, to tell an unchanged, grown or replaced file

Provides:
- A file's header and entries at least as new as the call, also right after another process wrote it
- Entries in file order; picking the active branch is the caller's work

Invariants:
- What it returns is shared and deeply frozen: changing it throws
- An append is accepted only when the last 1,024 bytes before it are the ones last seen, else the file is read whole; a rewrite further back in a file that also grew goes unnoticed
- Reads of one file run one after another and each checks the file itself; joining a running read could answer content older than the caller's own write
- The release timers are unreferenced, so they never keep the service or a test alive

State:
- Parsed files in memory, up to 256 MB of file size, least recently used dropped first; one not read for five minutes is released

Facts:
- A whole file is parsed and frozen in 2 MB slices with turns of the event loop between them, so a long session does not stall the service; appended bytes are parsed in one piece
- Memory use can reach about 600 MB, since a parsed file takes 1.3 to 2.4 times its size
- A file larger than the limit is not kept: a read parses it anew unless it waited for another read of the same file
- A last line without a newline is returned when complete but parsed again next time, since Pi may still be writing it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../../files.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFileCache`](#interface-SessionFileCache) | class | ×3 | ×4 |  | `packages/harness-bridge/src/pi/service/sessionFiles.ts:29-106` |
| [`StoredSession`](#interface-StoredSession) | type | ×0 | ×0 | A session file as read; shared between callers and deeply frozen. | `packages/harness-bridge/src/pi/service/sessionFiles.ts:13-19` |
| [`UNUSED_FILE_RELEASE_MS`](#interface-UNUSED_FILE_RELEASE_MS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/service/sessionFiles.ts:8` |

<a id="interface-SessionFileCache"></a>

**`SessionFileCache`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:29-106` · class · ×3 files · ×4 uses

```ts
export class SessionFileCache
```

<a id="interface-StoredSession"></a>

**`StoredSession`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:13-19` · type · ×0 files · ×0 uses

```ts
export type StoredSession
```

A session file as read; shared between callers and deeply frozen.

<a id="interface-UNUSED_FILE_RELEASE_MS"></a>

**`UNUSED_FILE_RELEASE_MS`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:8` · constant · ×0 files · ×0 uses

```ts
export const UNUSED_FILE_RELEASE_MS
```
