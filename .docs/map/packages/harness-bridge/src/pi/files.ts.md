# `packages/harness-bridge/src/pi/files.ts`

File helpers of the Pi engine: atomic writes, reads that tolerate missing files, and detecting changed or grown files.

The Pi service keeps its state in files that other processes also read, and follows session files Pi appends to. These helpers make sure a reader never sees a half-written file and that a reader of a growing file can tell whether to read on or start over.

Provides:
- Writes where a reader sees the old or the new file whole; the parent directory is created
- Reads that answer `undefined` for a missing file only and throw every other error
- File stats that tell unchanged, grown and replaced files apart

Facts:
- A grown file is not proof of an append: a rewrite in place can also leave it larger, so callers check the content
- Reading a byte range answers fewer bytes when the file got shorter meanwhile
- A read treats only `ENOENT` as missing, while the stats also treat `ENOTDIR` as missing
- The synchronous write leaves its temporary file behind when it fails; the asynchronous one removes it

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](launch.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/eventLog.ts`](service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](service/sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/stepHooks.ts`](service/stepHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](service/writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeFileByRename`](#interface-writeFileByRename) | function | ×7 | ×7 |  | `packages/harness-bridge/src/pi/files.ts:50-60` |
| [`readFileUnlessMissing`](#interface-readFileUnlessMissing) | function | ×6 | ×6 | `undefined` when the file does not exist. | `packages/harness-bridge/src/pi/files.ts:70-77` |
| [`NEWLINE`](#interface-NEWLINE) | constant | ×4 | ×6 | The byte ending each line of a JSONL file. | `packages/harness-bridge/src/pi/files.ts:9` |
| [`readBytes`](#interface-readBytes) | function | ×3 | ×4 | Bytes `[start, end)` of `path`; fewer when the file is shorter by now. | `packages/harness-bridge/src/pi/files.ts:39-48` |
| [`readFileUnlessMissingSync`](#interface-readFileUnlessMissingSync) | function | ×3 | ×3 |  | `packages/harness-bridge/src/pi/files.ts:79-86` |
| [`FileStats`](#interface-FileStats) | type | ×2 | ×9 |  | `packages/harness-bridge/src/pi/files.ts:11` |
| [`fileStats`](#interface-fileStats) | function | ×2 | ×3 | `null` when there is no file at `path`. | `packages/harness-bridge/src/pi/files.ts:14-23` |
| [`hasGrown`](#interface-hasGrown) | function | ×2 | ×2 | Whether the same file is larger now: an append, or also a rewrite in place. | `packages/harness-bridge/src/pi/files.ts:34-36` |
| [`isUnchanged`](#interface-isUnchanged) | function | ×2 | ×3 |  | `packages/harness-bridge/src/pi/files.ts:25-31` |
| [`writeFileByRenameSync`](#interface-writeFileByRenameSync) | function | ×2 | ×2 |  | `packages/harness-bridge/src/pi/files.ts:62-67` |
| [`isMissingPathError`](#interface-isMissingPathError) | function | ×1 | ×2 | Whether a path does not exist, also because a part of it is no directory. | `packages/harness-bridge/src/pi/files.ts:93-96` |

<a id="interface-writeFileByRename"></a>

**`writeFileByRename`** · `packages/harness-bridge/src/pi/files.ts:50-60` · function · ×7 files · ×7 uses

```ts
export async function writeFileByRename(file: string, content: string): Promise<void>
```

<a id="interface-readFileUnlessMissing"></a>

**`readFileUnlessMissing`** · `packages/harness-bridge/src/pi/files.ts:70-77` · function · ×6 files · ×6 uses

```ts
export async function readFileUnlessMissing(file: string): Promise<string | undefined>
```

`undefined` when the file does not exist.

<a id="interface-NEWLINE"></a>

**`NEWLINE`** · `packages/harness-bridge/src/pi/files.ts:9` · constant · ×4 files · ×6 uses

```ts
export const NEWLINE
```

The byte ending each line of a JSONL file.

<a id="interface-readBytes"></a>

**`readBytes`** · `packages/harness-bridge/src/pi/files.ts:39-48` · function · ×3 files · ×4 uses

```ts
export async function readBytes(path: string, start: number, end: number): Promise<Buffer>
```

Bytes `[start, end)` of `path`; fewer when the file is shorter by now.

<a id="interface-readFileUnlessMissingSync"></a>

**`readFileUnlessMissingSync`** · `packages/harness-bridge/src/pi/files.ts:79-86` · function · ×3 files · ×3 uses

```ts
export function readFileUnlessMissingSync(file: string): string | undefined
```

<a id="interface-FileStats"></a>

**`FileStats`** · `packages/harness-bridge/src/pi/files.ts:11` · type · ×2 files · ×9 uses

```ts
export type FileStats
```

<a id="interface-fileStats"></a>

**`fileStats`** · `packages/harness-bridge/src/pi/files.ts:14-23` · function · ×2 files · ×3 uses

```ts
export async function fileStats(path: string): Promise<FileStats | null>
```

`null` when there is no file at `path`.

<a id="interface-hasGrown"></a>

**`hasGrown`** · `packages/harness-bridge/src/pi/files.ts:34-36` · function · ×2 files · ×2 uses

```ts
export function hasGrown(previous: FileStats, current: FileStats): boolean
```

Whether the same file is larger now: an append, or also a rewrite in place.

<a id="interface-isUnchanged"></a>

**`isUnchanged`** · `packages/harness-bridge/src/pi/files.ts:25-31` · function · ×2 files · ×3 uses

```ts
export function isUnchanged(previous: FileStats, current: FileStats): boolean
```

<a id="interface-writeFileByRenameSync"></a>

**`writeFileByRenameSync`** · `packages/harness-bridge/src/pi/files.ts:62-67` · function · ×2 files · ×2 uses

```ts
export function writeFileByRenameSync(file: string, content: string): void
```

<a id="interface-isMissingPathError"></a>

**`isMissingPathError`** · `packages/harness-bridge/src/pi/files.ts:93-96` · function · ×1 files · ×2 uses

```ts
export function isMissingPathError(error: unknown): boolean
```

Whether a path does not exist, also because a part of it is no directory.
