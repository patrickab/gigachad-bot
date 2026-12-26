# `packages/memory-store/ts/util.ts`

Shared basics of the memory-store library: its error type, tolerant JSON-lines reading and safe file writes.

Provides:
- The library's base error class, whose code tells callers what went wrong; the log's `StaleEdit` extends it
- File writes that readers see either whole or not at all
- A fallback value for missing files, with every other error passed on

Invariants:
- A failed write removes its temporary file and leaves the old file as it was

Facts:
- The JSON-lines reader silently skips torn and non-object lines, so a caller that must notice corruption has to check for it
- A new failure code must be added to the shared code list here

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/cli/main.ts`](cli/main.ts.md)
- [`packages/memory-store/ts/index.ts`](index.ts.md)
- [`packages/memory-store/ts/lock.ts`](lock.ts.md)
- [`packages/memory-store/ts/log/records.ts`](log/records.ts.md)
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
| [`MemoryStoreError`](#interface-MemoryStoreError) | class | ×24 | ×121 | The library's only error: one sentence with a code. | `packages/memory-store/ts/util.ts:12-19` |
| [`ifMissing`](#interface-ifMissing) | function | ×9 | ×15 | `promise`'s value, `missing` when it rejects with ENOENT; every other error is rethrown. | `packages/memory-store/ts/util.ts:27-32` |
| [`writeAtomic`](#interface-writeAtomic) | function | ×6 | ×7 | Writes `text` to `path` through a temp file and a rename; `mode` sets the exact permission bits. | `packages/memory-store/ts/util.ts:51-62` |
| [`isBusy`](#interface-isBusy) | function | ×4 | ×4 | Whether `error` is the `busy` MemoryStoreError: another holds the lock. | `packages/memory-store/ts/util.ts:22-24` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×2 | ×1 | Store codes, log codes and the codes of both. | `packages/memory-store/ts/util.ts:6-9` |
| [`jsonLines`](#interface-jsonLines) | function | ×2 | ×2 | The JSON objects of `text`, one per line; blank, torn and non-object lines are skipped. | `packages/memory-store/ts/util.ts:39-48` |

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `packages/memory-store/ts/util.ts:12-19` · class · ×24 files · ×121 uses

```ts
export class MemoryStoreError extends Error
```

The library's only error: one sentence with a code.

<a id="interface-ifMissing"></a>

**`ifMissing`** · `packages/memory-store/ts/util.ts:27-32` · function · ×9 files · ×15 uses

```ts
export function ifMissing<T, M>(promise: Promise<T>, missing: M): Promise<T | M>
```

`promise`'s value, `missing` when it rejects with ENOENT; every other error is rethrown.

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `packages/memory-store/ts/util.ts:51-62` · function · ×6 files · ×7 uses

```ts
export async function writeAtomic(path: string, text: string, mode?: number): Promise<void>
```

Writes `text` to `path` through a temp file and a rename; `mode` sets the exact permission bits.

<a id="interface-isBusy"></a>

**`isBusy`** · `packages/memory-store/ts/util.ts:22-24` · function · ×4 files · ×4 uses

```ts
export function isBusy(error: unknown): boolean
```

Whether `error` is the `busy` MemoryStoreError: another holds the lock.

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `packages/memory-store/ts/util.ts:6-9` · type · ×2 files · ×1 uses

```ts
export type ErrorCode
```

Store codes, log codes and the codes of both.

<a id="interface-jsonLines"></a>

**`jsonLines`** · `packages/memory-store/ts/util.ts:39-48` · function · ×2 files · ×2 uses

```ts
export function jsonLines<T = Record<string, unknown>>(text: string): T[]
```

The JSON objects of `text`, one per line; blank, torn and non-object lines are skipped.
