# `packages/harness-bridge/src/files.ts`

File helpers of harness-bridge: replace-by-rename writes, reads that accept a missing file, and change detection.

Consumes:
- Node's file system calls

Provides:
- Writes that readers never see half done: a temporary file beside the target, then a rename, with missing parent directories created
- Reads that answer `undefined` for a missing path, a path running through a file included; other errors are thrown
- Change detection by inode, size and modification time in nanoseconds

Facts:
- Only the async write can sync to disk before the rename (`isSynced`) and set a mode; the sync variant does neither, so it is not safe against a power failure
- A failed async write removes its temporary file; the sync variant has no such cleanup
- Growth with the same inode is also a rewrite in place that made the file longer, not only an append
- `isFile` answers false for any stat error, not only for a missing path

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imported by

- [`packages/harness-bridge/src/agents/layerKinds.ts`](agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](library/library.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](library/storage.ts.md)
- [`packages/harness-bridge/src/pi/catalogue.ts`](pi/catalogue.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](pi/launch.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](pi/marks.ts.md)
- [`packages/harness-bridge/src/pi/service/eventLog.ts`](pi/service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](pi/service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](pi/service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](pi/service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](pi/service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](pi/service/sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](pi/service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](pi/service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](pi/service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](pi/service/writerLock.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](pi/sessionFile.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md)
- [`packages/harness-bridge/src/skills/skills.ts`](skills/skills.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tools/tokenStore.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readFileUnlessMissing`](#interface-readFileUnlessMissing) | function | ×12 | ×12 | `undefined` when the file does not exist. | `packages/harness-bridge/src/files.ts:84-86` |
| [`writeFileByRename`](#interface-writeFileByRename) | function | ×11 | ×11 | `mode`: the file's permissions. `isSynced`: on disk before the rename, so that a power failure leaves the old file or… | `packages/harness-bridge/src/files.ts:54-74` |
| [`unlessMissing`](#interface-unlessMissing) | function | ×7 | ×7 | What `access` to a path answers; `undefined` when the path does not exist. | `packages/harness-bridge/src/files.ts:98-105` |
| [`NEWLINE`](#interface-NEWLINE) | constant | ×5 | ×8 | The byte ending each line of a JSONL file. | `packages/harness-bridge/src/files.ts:9` |
| [`readBytes`](#interface-readBytes) | function | ×4 | ×5 | Bytes `[start, end)` of `path`; fewer when the file is shorter by now. | `packages/harness-bridge/src/files.ts:39-48` |
| [`readFileUnlessMissingSync`](#interface-readFileUnlessMissingSync) | function | ×4 | ×4 |  | `packages/harness-bridge/src/files.ts:88-95` |
| [`fileStats`](#interface-fileStats) | function | ×3 | ×4 | `null` when there is no file at `path`. | `packages/harness-bridge/src/files.ts:14-18` |
| [`isFile`](#interface-isFile) | function | ×3 | ×3 | Whether `path` can be looked at and is a file. | `packages/harness-bridge/src/files.ts:34-36` |
| [`FileStats`](#interface-FileStats) | type | ×2 | ×9 |  | `packages/harness-bridge/src/files.ts:11` |
| [`hasGrown`](#interface-hasGrown) | function | ×2 | ×2 | Whether the same file is larger now: an append, or also a rewrite in place. | `packages/harness-bridge/src/files.ts:29-31` |
| [`isUnchanged`](#interface-isUnchanged) | function | ×2 | ×3 |  | `packages/harness-bridge/src/files.ts:20-26` |
| [`writeFileByRenameSync`](#interface-writeFileByRenameSync) | function | ×1 | ×2 |  | `packages/harness-bridge/src/files.ts:76-81` |

<a id="interface-readFileUnlessMissing"></a>

**`readFileUnlessMissing`** · `packages/harness-bridge/src/files.ts:84-86` · function · ×12 files · ×12 uses

```ts
export function readFileUnlessMissing(file: string): Promise<string | undefined>
```

`undefined` when the file does not exist.

<a id="interface-writeFileByRename"></a>

**`writeFileByRename`** · `packages/harness-bridge/src/files.ts:54-74` · function · ×11 files · ×11 uses

```ts
export async function writeFileByRename(
  file: string,
  content: string,
  options: { mode?: number; isSynced?: boolean } = {},
): Promise<void>
```

`mode`: the file's permissions. `isSynced`: on disk before the rename, so that a power failure leaves the old file or
the new one, never an empty one.

<a id="interface-unlessMissing"></a>

**`unlessMissing`** · `packages/harness-bridge/src/files.ts:98-105` · function · ×7 files · ×7 uses

```ts
export async function unlessMissing<Result>(access: Promise<Result>): Promise<Result | undefined>
```

What `access` to a path answers; `undefined` when the path does not exist.

<a id="interface-NEWLINE"></a>

**`NEWLINE`** · `packages/harness-bridge/src/files.ts:9` · constant · ×5 files · ×8 uses

```ts
export const NEWLINE
```

The byte ending each line of a JSONL file.

<a id="interface-readBytes"></a>

**`readBytes`** · `packages/harness-bridge/src/files.ts:39-48` · function · ×4 files · ×5 uses

```ts
export async function readBytes(path: string, start: number, end: number): Promise<Buffer>
```

Bytes `[start, end)` of `path`; fewer when the file is shorter by now.

<a id="interface-readFileUnlessMissingSync"></a>

**`readFileUnlessMissingSync`** · `packages/harness-bridge/src/files.ts:88-95` · function · ×4 files · ×4 uses

```ts
export function readFileUnlessMissingSync(file: string): string | undefined
```

<a id="interface-fileStats"></a>

**`fileStats`** · `packages/harness-bridge/src/files.ts:14-18` · function · ×3 files · ×4 uses

```ts
export async function fileStats(path: string): Promise<FileStats | null>
```

`null` when there is no file at `path`.

<a id="interface-isFile"></a>

**`isFile`** · `packages/harness-bridge/src/files.ts:34-36` · function · ×3 files · ×3 uses

```ts
export async function isFile(path: string): Promise<boolean>
```

Whether `path` can be looked at and is a file.

<a id="interface-FileStats"></a>

**`FileStats`** · `packages/harness-bridge/src/files.ts:11` · type · ×2 files · ×9 uses

```ts
export type FileStats
```

<a id="interface-hasGrown"></a>

**`hasGrown`** · `packages/harness-bridge/src/files.ts:29-31` · function · ×2 files · ×2 uses

```ts
export function hasGrown(previous: FileStats, current: FileStats): boolean
```

Whether the same file is larger now: an append, or also a rewrite in place.

<a id="interface-isUnchanged"></a>

**`isUnchanged`** · `packages/harness-bridge/src/files.ts:20-26` · function · ×2 files · ×3 uses

```ts
export function isUnchanged(previous: FileStats, current: FileStats): boolean
```

<a id="interface-writeFileByRenameSync"></a>

**`writeFileByRenameSync`** · `packages/harness-bridge/src/files.ts:76-81` · function · ×1 files · ×2 uses

```ts
export function writeFileByRenameSync(file: string, content: string): void
```
