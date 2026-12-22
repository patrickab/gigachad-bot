# `packages/memory-store/ts/store/write.ts`

Mutating operations of the memory store: create a memory_store and apply add/update/retire ops under the root lock.

Every operation runs under the root's one pid lock <root>/.locks/root.pidlock; there are no per-file locks.

Consumes:
- lock.ts withLock
- store/paths.ts, store/memory.ts
- util.ts

Provides:
- createMemoryStore, applyMemoryOps and their op/result types

Invariants:
- One pid lock per root

Facts:
- withRootLock is a copy of the per-process queue also in log/records.ts and user_memory/edit.ts
- createMemoryStore is also called by user_memory and repo_map/store.ts prepareStoreForAppend

## Directory

- [`packages/memory-store/ts/store/`](../store.md)

## Imports

- [`packages/memory-store/ts/lock.ts`](../lock.ts.md)
- [`packages/memory-store/ts/store/memory.ts`](memory.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/store/index.ts`](index.ts.md)
- [`packages/memory-store/ts/user_memory/edit.ts`](../user_memory/edit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createMemoryStore`](#interface-createMemoryStore) | function | ×4 | ×3 | Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones. | `packages/memory-store/ts/store/write.ts:98-113` |
| [`MemoryOpResult`](#interface-MemoryOpResult) | type | ×2 | ×1 |  | `packages/memory-store/ts/store/write.ts:41-43` |
| [`applyMemoryOps`](#interface-applyMemoryOps) | function | ×2 | ×1 | One result per op, in the order of `ops`; `ops` is unvalidated input. | `packages/memory-store/ts/store/write.ts:281-289` |
| [`CreatedMemoryStore`](#interface-CreatedMemoryStore) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/write.ts:32` |
| [`MemoryOp`](#interface-MemoryOp) | type | ×1 | ×0 |  | `packages/memory-store/ts/store/write.ts:34-39` |

<a id="interface-createMemoryStore"></a>

**`createMemoryStore`** · `packages/memory-store/ts/store/write.ts:98-113` · function · ×4 files · ×3 uses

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

**`applyMemoryOps`** · `packages/memory-store/ts/store/write.ts:281-289` · function · ×2 files · ×1 uses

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
