# `packages/memory-store/ts/store/write.ts`

Changes memory stores: creates them and applies batches of fact and document edits under one lock.

The store API's writer of memories and documents; the agent factory writes a plan's `run/report.md` into its store without it. A batch of edits is grouped by target file, each file is read, changed and written once, and the caller gets one result per edit.

Consumes:
- Unvalidated edits from callers; each is checked here before it touches a file
- The pid lock and atomic file write of the package

Provides:
- Idempotent creation of a store; declared directories only ever grow
- One result per edit in call order; a bad edit is a failed result, not an exception

Invariants:
- This file writes stores, memories and documents under the one lock of their root, `<root>/.locks/root.pidlock`, not under per-file locks; the logs under the same root have a lock file each
- Folders are created with mode 0700 and files with 0600

Facts:
- A batch is not all-or-nothing: the good edits of a file are written even when others of that file fail
- `retire` deletes the fact, it leaves no trace in the file
- `add` creates a missing memory only when it brings a description; every other fact edit needs an existing one
- The brainstorm mark is sticky: creating the store again without it keeps it
- The store is checked before the lock is taken so that a missing store creates no lock folder
- A file-system error while one file is read or written fails that file's edits as `invalid_path`, the other files are still written; one while the edits' paths are resolved rejects the whole call

## Directory

- [`packages/memory-store/ts/store/`](../store.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](../lock.ts.md)
- [`packages/memory-store/ts/store/memory.ts`](memory.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/store/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createMemoryStore`](#interface-createMemoryStore) | function | ×6 | ×5 | Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones. | `packages/memory-store/ts/store/write.ts:87-102` |
| [`MemoryOpResult`](#interface-MemoryOpResult) | type | ×2 | ×1 |  | `packages/memory-store/ts/store/write.ts:41-43` |
| [`applyMemoryOps`](#interface-applyMemoryOps) | function | ×2 | ×1 | One result per op, in the order of `ops`; `ops` is unvalidated input. | `packages/memory-store/ts/store/write.ts:270-278` |
| [`CreatedMemoryStore`](#interface-CreatedMemoryStore) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/write.ts:32` |
| [`MemoryOp`](#interface-MemoryOp) | type | ×1 | ×0 |  | `packages/memory-store/ts/store/write.ts:34-39` |

<a id="interface-createMemoryStore"></a>

**`createMemoryStore`** · `packages/memory-store/ts/store/write.ts:87-102` · function · ×6 files · ×5 uses

```ts
export async function createMemoryStore(
  memoryStore: string,
  directories: readonly string[] = [],
  options: StoreOptions & { brainstorm?: true } = {},
): Promise<CreatedMemoryStore>
```

Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones.

- `brainstorm: true` marks the store in its marker; the mark is sticky, a later create without it keeps it

<a id="interface-MemoryOpResult"></a>

**`MemoryOpResult`** · `packages/memory-store/ts/store/write.ts:41-43` · type · ×2 files · ×1 uses

```ts
export type MemoryOpResult
```

<a id="interface-applyMemoryOps"></a>

**`applyMemoryOps`** · `packages/memory-store/ts/store/write.ts:270-278` · function · ×2 files · ×1 uses

```ts
export async function applyMemoryOps(
  memoryStore: string,
  ops: readonly unknown[],
  options: StoreOptions = {},
): Promise<MemoryOpResult[]>
```

One result per op, in the order of `ops`; `ops` is unvalidated input.

<a id="interface-CreatedMemoryStore"></a>

**`CreatedMemoryStore`** · `packages/memory-store/ts/store/write.ts:32` · interface · ×1 files · ×0 uses

```ts
export interface CreatedMemoryStore
```

<a id="interface-MemoryOp"></a>

**`MemoryOp`** · `packages/memory-store/ts/store/write.ts:34-39` · type · ×1 files · ×0 uses

```ts
export type MemoryOp
```
