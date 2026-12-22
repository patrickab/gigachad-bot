# `ts/store/write.ts`

Mutating store operations: create a memory_store and apply batches of fact, description and document ops.

createMemoryStore idempotently makes a store with its marker and declared directories (brainstorm mark is sticky). applyMemoryOps validates unvalidated ops and applies them per target file as one read-apply-write transaction, returning one result per op. Everything runs under one pid lock per root, with an in-process queue.

Consumes:
- ts/lock.ts (withLock)
- ts/util.ts (MemoryStoreError, writeAtomic)
- ts/store/memory.ts
- ts/store/paths.ts

Provides:
- createMemoryStore, applyMemoryOps
- Types MemoryOp, MemoryOpResult, CreatedMemoryStore

Invariants:
- One lock file `<root>/.locks/root.pidlock`, wait up to 30 s, then busy; no per-file locks
- add needs text and, for a new memory, a description; add takes no id; update and retire need an id
- update keeps the id and sets updated; retire deletes the fact; empty memories remain as files
- Every write drops legacy retired facts; files are written atomically with mode 0600, directories 0700
- A failed op yields an error result and does not stop the other ops; file-system errors become invalid_path results
- Declared directories are one path segment each

State:
- lockQueues: in-process queue per lock path

## Directory

- [`ts/store/`](../store.md)

## Imports

- [`ts/lock.ts`](../lock.ts.md)
- [`ts/store/memory.ts`](memory.ts.md)
- [`ts/store/paths.ts`](paths.ts.md)
- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/store/index.ts`](index.ts.md)
- [`ts/user_memory/edit.ts`](../user_memory/edit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createMemoryStore`](#interface-createMemoryStore) | function | ×3 | ×2 | Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones. | `ts/store/write.ts:98-113` |
| [`MemoryOpResult`](#interface-MemoryOpResult) | type | ×2 | ×1 |  | `ts/store/write.ts:41-43` |
| [`applyMemoryOps`](#interface-applyMemoryOps) | function | ×2 | ×1 | One result per op, in the order of `ops`; `ops` is unvalidated input. | `ts/store/write.ts:281-289` |
| [`CreatedMemoryStore`](#interface-CreatedMemoryStore) | interface | ×1 | ×0 |  | `ts/store/write.ts:32` |
| [`MemoryOp`](#interface-MemoryOp) | type | ×1 | ×0 |  | `ts/store/write.ts:34-39` |

<a id="interface-createMemoryStore"></a>

**`createMemoryStore`** · `ts/store/write.ts:98-113` · function · ×3 files · ×2 uses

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

**`MemoryOpResult`** · `ts/store/write.ts:41-43` · type · ×2 files · ×1 uses

```ts
export type MemoryOpResult
```

<a id="interface-applyMemoryOps"></a>

**`applyMemoryOps`** · `ts/store/write.ts:281-289` · function · ×2 files · ×1 uses

```ts
export async function applyMemoryOps(
  memoryStore: string,
  ops: readonly unknown[],
  options: StoreOptions = {},
): Promise<MemoryOpResult[]>
```

One result per op, in the order of `ops`; `ops` is unvalidated input.

<a id="interface-CreatedMemoryStore"></a>

**`CreatedMemoryStore`** · `ts/store/write.ts:32` · interface · ×1 files · ×0 uses

```ts
export interface CreatedMemoryStore
```

<a id="interface-MemoryOp"></a>

**`MemoryOp`** · `ts/store/write.ts:34-39` · type · ×1 files · ×0 uses

```ts
export type MemoryOp
```
