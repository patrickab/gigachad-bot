# `ts/util.ts`

Shared helpers: the one error class with its codes, ENOENT fallback, tolerant JSON-lines parsing, atomic writes.

Defines MemoryStoreError and the ErrorCode union used by both store and log, plus small helpers needed by lock, store and log modules. writeAtomic writes through a unique temp file and a rename, optionally forcing the permission bits.

Consumes:
- node:fs/promises

Provides:
- MemoryStoreError, ErrorCode
- isBusy, ifMissing
- jsonLines: skips blank, torn and non-object lines
- writeAtomic(path, text, mode?)

Invariants:
- ErrorCode is the closed set of codes dependents enumerate: invalid_path, memory_store_missing, undeclared_directory, corrupt, invalid_op, invalid, refused, failed, not_found, busy

## Directory

- [`ts/`](../ts.md)

## Imported by

- [`ts/cli/main.ts`](cli/main.ts.md)
- [`ts/index.ts`](index.ts.md)
- [`ts/lock.ts`](lock.ts.md)
- [`ts/log/records.ts`](log/records.ts.md)
- [`ts/render/sync.ts`](render/sync.ts.md)
- [`ts/render/tree.ts`](render/tree.ts.md)
- [`ts/store/memory.ts`](store/memory.ts.md)
- [`ts/store/paths.ts`](store/paths.ts.md)
- [`ts/store/read.ts`](store/read.ts.md)
- [`ts/store/write.ts`](store/write.ts.md)
- [`ts/user_memory/edit.ts`](user_memory/edit.ts.md)
- [`ts/user_memory/topics.ts`](user_memory/topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryStoreError`](#interface-MemoryStoreError) | class | ×11 | ×87 | The library's only error: one sentence with a code. | `ts/util.ts:12-19` |
| [`ifMissing`](#interface-ifMissing) | function | ×6 | ×11 | `promise`'s value, `missing` when it rejects with ENOENT; every other error is rethrown. | `ts/util.ts:27-32` |
| [`writeAtomic`](#interface-writeAtomic) | function | ×4 | ×5 | Writes `text` to `path` through a temp file and a rename; `mode` sets the exact permission bits. | `ts/util.ts:51-62` |
| [`isBusy`](#interface-isBusy) | function | ×3 | ×2 | Whether `error` is the `busy` MemoryStoreError: another holds the lock. | `ts/util.ts:22-24` |
| [`ErrorCode`](#interface-ErrorCode) | type | ×2 | ×1 | Store codes, log codes and the codes of both. | `ts/util.ts:6-9` |
| [`jsonLines`](#interface-jsonLines) | function | ×2 | ×2 | The JSON objects of `text`, one per line; blank, torn and non-object lines are skipped. | `ts/util.ts:39-48` |

<a id="interface-MemoryStoreError"></a>

**`MemoryStoreError`** · `ts/util.ts:12-19` · class · ×11 files · ×87 uses

```ts
export class MemoryStoreError extends Error
```

The library's only error: one sentence with a code.

<a id="interface-ifMissing"></a>

**`ifMissing`** · `ts/util.ts:27-32` · function · ×6 files · ×11 uses

```ts
export function ifMissing<T, M>(promise: Promise<T>, missing: M): Promise<T | M>
```

`promise`'s value, `missing` when it rejects with ENOENT; every other error is rethrown.

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `ts/util.ts:51-62` · function · ×4 files · ×5 uses

```ts
export async function writeAtomic(path: string, text: string, mode?: number): Promise<void>
```

Writes `text` to `path` through a temp file and a rename; `mode` sets the exact permission bits.

<a id="interface-isBusy"></a>

**`isBusy`** · `ts/util.ts:22-24` · function · ×3 files · ×2 uses

```ts
export function isBusy(error: unknown): boolean
```

Whether `error` is the `busy` MemoryStoreError: another holds the lock.

<a id="interface-ErrorCode"></a>

**`ErrorCode`** · `ts/util.ts:6-9` · type · ×2 files · ×1 uses

```ts
export type ErrorCode
```

Store codes, log codes and the codes of both.

<a id="interface-jsonLines"></a>

**`jsonLines`** · `ts/util.ts:39-48` · function · ×2 files · ×2 uses

```ts
export function jsonLines<T = Record<string, unknown>>(text: string): T[]
```

The JSON objects of `text`, one per line; blank, torn and non-object lines are skipped.
