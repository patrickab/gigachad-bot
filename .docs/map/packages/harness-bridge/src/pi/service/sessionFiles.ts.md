# `packages/harness-bridge/src/pi/service/sessionFiles.ts`

The service's one cache of parsed session files: every read path that needs a stored session's entries reads here.

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionFileCache`](#interface-SessionFileCache) | class | ×2 | ×3 |  | `packages/harness-bridge/src/pi/service/sessionFiles.ts:49-121` |
| [`MAX_CACHED_FILE_BYTES`](#interface-MAX_CACHED_FILE_BYTES) | constant | ×0 | ×0 | The sizes of the cached files summed, least recently used out first; a larger file is parsed at every read. | `packages/harness-bridge/src/pi/service/sessionFiles.ts:28` |
| [`StoredSession`](#interface-StoredSession) | type | ×0 | ×0 | A session file as read; shared between callers and frozen. | `packages/harness-bridge/src/pi/service/sessionFiles.ts:33-39` |

<a id="interface-SessionFileCache"></a>

**`SessionFileCache`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:49-121` · class · ×2 files · ×3 uses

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

**`StoredSession`** · `packages/harness-bridge/src/pi/service/sessionFiles.ts:33-39` · type · ×0 files · ×0 uses

```ts
export type StoredSession
```

A session file as read; shared between callers and frozen.
