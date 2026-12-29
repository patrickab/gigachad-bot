# `packages/memory-store/ts/util.ts`

Shared basics of the memory-store library: its error type, value and error checks, JSON lines and safe file writes.

Provides:
- The library's base error class, whose code tells callers what went wrong; the log's `StaleEdit` extends it
- File writes that readers see either whole or not at all
- A fallback value for missing files, with every other error passed on
- The one test for a plain object and the one test for an error that means no regular file is there

Invariants:
- A failed write removes its temporary file and leaves the old file as it was

Facts:
- The two missing-file rules differ: the fallback value covers only `ENOENT`, the error test also counts `EISDIR` and `ENOTDIR`
- The JSON-lines reader silently skips torn and non-object lines, so a caller that must notice corruption has to check for it
- A new failure code must be added to the shared code list here

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/cli/main.ts`](cli/main.ts.md)
- [`packages/memory-store/ts/index.ts`](index.ts.md)
- [`packages/memory-store/ts/lock.ts`](lock.ts.md)
- [`packages/memory-store/ts/log/records.ts`](log/records.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](plugin-kit.ts.md)
- [`packages/memory-store/ts/render/sync.ts`](render/sync.ts.md)
- [`packages/memory-store/ts/render/tree.ts`](render/tree.ts.md)
- [`packages/memory-store/ts/slot-pool.ts`](slot-pool.ts.md)
- [`packages/memory-store/ts/store/memory.ts`](store/memory.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](store/paths.ts.md)
- [`packages/memory-store/ts/store/read.ts`](store/read.ts.md)
- [`packages/memory-store/ts/store/write.ts`](store/write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryStoreError`](#interface-MemoryStoreError) | class | ×20 | ×112 |  | `packages/memory-store/ts/util.ts:10-17` |
| [`isRecord`](#interface-isRecord) | function | ×17 | ×27 | Whether `value` is an object that is neither null nor an array. | `packages/memory-store/ts/util.ts:40-42` |
| [`ifMissing`](#interface-ifMissing) | function | ×10 | ×18 | `promise`'s value, `missing` when it rejects with ENOENT; every other error is rethrown. | `packages/memory-store/ts/util.ts:25-30` |
| [`writeAtomic`](#interface-writeAtomic) | function | ×7 | ×8 | Writes `text` to `path` through a temp file and a rename; `mode` sets the exact permission bits. | `packages/memory-store/ts/util.ts:57-68` |
| [`isMissingFileError`](#interface-isMissingFileError) | function | ×5 | ×4 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `packages/memory-store/ts/util.ts:35-37` |
| [`isBusy`](#interface-isBusy) | function | ×4 | ×4 | Whether `error` is the `busy` MemoryStoreError: another holds the lock. | `packages/memory-store/ts/util.ts:20-22` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×2 | ×1 |  | `packages/memory-store/ts/util.ts:5-8` |
| [`jsonLines`](#interface-jsonLines) | function | ×2 | ×2 | The JSON objects of `text`, one per line; blank, torn and non-object lines are skipped. | `packages/memory-store/ts/util.ts:45-54` |

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `packages/memory-store/ts/util.ts:10-17` · class · ×20 files · ×112 uses

```ts
export class MemoryStoreError extends Error
```

<a id="interface-isRecord"></a>

**`isRecord`** · `packages/memory-store/ts/util.ts:40-42` · function · ×17 files · ×27 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

Whether `value` is an object that is neither null nor an array.

<a id="interface-ifMissing"></a>

**`ifMissing`** · `packages/memory-store/ts/util.ts:25-30` · function · ×10 files · ×18 uses

```ts
export function ifMissing<T, M>(promise: Promise<T>, missing: M): Promise<T | M>
```

`promise`'s value, `missing` when it rejects with ENOENT; every other error is rethrown.

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `packages/memory-store/ts/util.ts:57-68` · function · ×7 files · ×8 uses

```ts
export async function writeAtomic(path: string, text: string, mode?: number): Promise<void>
```

Writes `text` to `path` through a temp file and a rename; `mode` sets the exact permission bits.

<a id="interface-isMissingFileError"></a>

**`isMissingFileError`** · `packages/memory-store/ts/util.ts:35-37` · function · ×5 files · ×4 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

<a id="interface-isBusy"></a>

**`isBusy`** · `packages/memory-store/ts/util.ts:20-22` · function · ×4 files · ×4 uses

```ts
export function isBusy(error: unknown): boolean
```

Whether `error` is the `busy` MemoryStoreError: another holds the lock.

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `packages/memory-store/ts/util.ts:5-8` · type · ×2 files · ×1 uses

```ts
export type ErrorCode
```

<a id="interface-jsonLines"></a>

**`jsonLines`** · `packages/memory-store/ts/util.ts:45-54` · function · ×2 files · ×2 uses

```ts
export function jsonLines<T = Record<string, unknown>>(text: string): T[]
```

The JSON objects of `text`, one per line; blank, torn and non-object lines are skipped.
