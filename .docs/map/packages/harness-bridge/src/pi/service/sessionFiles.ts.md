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
- Memory use can reach about 600 MB, since a parsed file takes 1.3 to 2.4 times its size
- A file larger than the limit is not kept: a read parses it anew unless it waited for another read of the same file
- A last line without a newline is returned when complete but parsed again next time, since Pi may still be writing it

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFileCache`](#interface-SessionFileCache) | class | ×3 | ×4 |  | `packages/harness-bridge/src/pi/service/sessionFiles.ts:51-129` |
| [`MAX_CACHED_FILE_BYTES`](#interface-MAX_CACHED_FILE_BYTES) | constant | ×0 | ×0 | The sizes of the cached files summed, least recently used out first; a larger file is parsed at every read. | `packages/harness-bridge/src/pi/service/sessionFiles.ts:28` |
| [`StoredSession`](#interface-StoredSession) | type | ×0 | ×0 | A session file as read; shared between callers and frozen. | `packages/harness-bridge/src/pi/service/sessionFiles.ts:35-41` |
| [`UNUSED_FILE_RELEASE_MS`](#interface-UNUSED_FILE_RELEASE_MS) | constant | ×0 | ×0 | How long a file stays cached after its last read; reading one anew costs little (285 ms for 100 MB). | `packages/harness-bridge/src/pi/service/sessionFiles.ts:30` |

<a id="interface-SessionFileCache"></a>

**`SessionFileCache`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:51-129` · class · ×3 files · ×4 uses

```ts
export class SessionFileCache
```

<a id="interface-MAX_CACHED_FILE_BYTES"></a>

**`MAX_CACHED_FILE_BYTES`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:28` · constant · ×0 files · ×0 uses

```ts
export const MAX_CACHED_FILE_BYTES
```

The sizes of the cached files summed, least recently used out first; a larger file is parsed at every read.
- Room for the few largest sessions in use at once (40 to 90 MB each) beside many usual ones
- Costs up to about 600 MB of memory: a parsed 105 MB file took 1.3 to 2.4 times its size (process RSS), the most
  with text beyond Latin-1, which takes two bytes per character

<a id="interface-StoredSession"></a>

**`StoredSession`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:35-41` · type · ×0 files · ×0 uses

```ts
export type StoredSession
```

A session file as read; shared between callers and frozen.

<a id="interface-UNUSED_FILE_RELEASE_MS"></a>

**`UNUSED_FILE_RELEASE_MS`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:30` · constant · ×0 files · ×0 uses

```ts
export const UNUSED_FILE_RELEASE_MS
```

How long a file stays cached after its last read; reading one anew costs little (285 ms for 100 MB).
