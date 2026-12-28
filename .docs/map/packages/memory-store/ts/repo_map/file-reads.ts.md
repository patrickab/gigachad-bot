# `packages/memory-store/ts/repo_map/file-reads.ts`

Records which files a piece of work reads, so that its result can be kept until one of them changes.

Provides:
- A fingerprint of the files read, whether they were settled and whether they are still unchanged

Invariants:
- Code that opens a file or lists a directory a kept result depends on calls `recordFileRead` just before; reads through `readStoreLog`, `readTree` and the disk reads of `notes/read.ts` do, a raw `readFile` elsewhere is not noticed

Facts:
- A file changed within 20 ms before the work began counts as unsettled: 20 ms is twice the longest Linux kernel tick, and a file system with coarser times, such as whole seconds, is not covered
- Recording does nothing outside `recordingFileReads`

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](module-map/module-lines.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](notes/kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](notes/versions.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordFileRead`](#interface-recordFileRead) | function | ×4 | ×7 | Note that the file or directory at `path` (absolute, may be missing) is about to be read; does nothing outside… | `packages/memory-store/ts/repo_map/file-reads.ts:31-35` |
| [`FileReads`](#interface-FileReads) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/file-reads.ts:13-19` |
| [`recordingFileReads`](#interface-recordingFileReads) | function | ×1 | ×1 | The result of `work` with the files it read. | `packages/memory-store/ts/repo_map/file-reads.ts:38-48` |
| [`FILE_TIME_STEP_MS`](#interface-FILE_TIME_STEP_MS) | constant | ×0 | ×0 | Twice the longest tick of the Linux kernel, by which it advances the times of files. | `packages/memory-store/ts/repo_map/file-reads.ts:11` |

<a id="interface-recordFileRead"></a>

**`recordFileRead`** · `packages/memory-store/ts/repo_map/file-reads.ts:31-35` · function · ×4 files · ×7 uses

```ts
export function recordFileRead(path: string): void
```

Note that the file or directory at `path` (absolute, may be missing) is about to be read; does nothing outside `recordingFileReads`.

<a id="interface-FileReads"></a>

**`FileReads`** · `packages/memory-store/ts/repo_map/file-reads.ts:13-19` · interface · ×1 files · ×1 uses

```ts
export interface FileReads
```

<a id="interface-recordingFileReads"></a>

**`recordingFileReads`** · `packages/memory-store/ts/repo_map/file-reads.ts:38-48` · function · ×1 files · ×1 uses

```ts
export async function recordingFileReads<T>(work: () => Promise<T>): Promise<{ result: T; reads: FileReads }>
```

The result of `work` with the files it read.

<a id="interface-FILE_TIME_STEP_MS"></a>

**`FILE_TIME_STEP_MS`** · `packages/memory-store/ts/repo_map/file-reads.ts:11` · constant · ×0 files · ×0 uses

```ts
export const FILE_TIME_STEP_MS
```

Twice the longest tick of the Linux kernel, by which it advances the times of files.
