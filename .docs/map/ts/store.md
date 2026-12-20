# `ts/store`

Memory store library: file format, safe paths, read-only listing and locked mutating operations on memory files.

Implements the memory store, a root directory marked by `.memory_store` holding memory files of facts, documents and declared directories. It is split into format (strict load and stable dump), path safety (root choice, no escape through symlinks), reads (lock-free) and writes (create store, apply op batches under one pid lock per root). The index exposes the public API used by the CLI and other library code.

## Boundaries

- Consumers should import through index.ts; memory.ts and most paths helpers are internal
- Imported by ts/cli and other ts/ code
- memory.ts knows nothing of roots or locks

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](store/index.ts.md)   | Store surface: the public exports of the memory store API. |
| [`memory.ts`](store/memory.ts.md) | The memory file format: strict loading, stable dump, active facts, ids and timestamps. |
| [`paths.ts`](store/paths.ts.md)   | Path validation and resolution: root choice, safe segments, memory_store marker, declared directories. |
| [`read.ts`](store/read.ts.md)     | Read-only listing and reading of memory_stores, memories and documents, with text rendering. |
| [`write.ts`](store/write.ts.md)   | Mutating store operations: create a memory_store and apply batches of fact, description and document ops. |

## Imports from

- [`ts/`](../ts.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryOpResult`](store/write.ts.md#interface-MemoryOpResult) | re-export | ×1 | ×1 | from ts/store/write.ts | `ts/store/index.ts:9` |
| [`MemoryOpResult`](store/write.ts.md#interface-MemoryOpResult) | type | ×1 | ×1 |  | `ts/store/write.ts:41-43` |
| [`applyMemoryOps`](store/write.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from ts/store/write.ts | `ts/store/index.ts:5` |
| [`applyMemoryOps`](store/write.ts.md#interface-applyMemoryOps) | function | ×1 | ×1 | One result per op, in the order of `ops`; `ops` is unvalidated input. | `ts/store/write.ts:281-289` |
| [`createMemoryStore`](store/write.ts.md#interface-createMemoryStore) | re-export | ×1 | ×1 | from ts/store/write.ts | `ts/store/index.ts:6` |
| [`createMemoryStore`](store/write.ts.md#interface-createMemoryStore) | function | ×1 | ×1 | Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones. | `ts/store/write.ts:98-113` |
| [`listMemories`](store/read.ts.md#interface-listMemories) | re-export | ×1 | ×1 | from ts/store/read.ts | `ts/store/index.ts:12` |
| [`listMemories`](store/read.ts.md#interface-listMemories) | function | ×1 | ×1 |  | `ts/store/read.ts:102-141` |
| [`readMemories`](store/read.ts.md#interface-readMemories) | re-export | ×1 | ×1 | from ts/store/read.ts | `ts/store/index.ts:14` |
| [`readMemories`](store/read.ts.md#interface-readMemories) | function | ×1 | ×1 |  | `ts/store/read.ts:229-239` |
| [`renderList`](store/read.ts.md#interface-renderList) | re-export | ×1 | ×1 | from ts/store/read.ts | `ts/store/index.ts:16` |
| [`renderList`](store/read.ts.md#interface-renderList) | function | ×1 | ×1 |  | `ts/store/read.ts:143-170` |

**`MemoryOpResult`** · `ts/store/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/write.ts`](store/write.ts.md#interface-MemoryOpResult)

**`MemoryOpResult`** · `ts/store/write.ts:41-43` · type · ×1 files · ×1 uses

```ts
export type MemoryOpResult
```

**`applyMemoryOps`** · `ts/store/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/write.ts`](store/write.ts.md#interface-applyMemoryOps)

**`applyMemoryOps`** · `ts/store/write.ts:281-289` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(
  memoryStore: string,
  ops: readonly unknown[],
  options: StoreOptions = {},
): Promise<MemoryOpResult[]>
```

One result per op, in the order of `ops`; `ops` is unvalidated input.

**`createMemoryStore`** · `ts/store/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/write.ts`](store/write.ts.md#interface-createMemoryStore)

**`createMemoryStore`** · `ts/store/write.ts:98-113` · function · ×1 files · ×1 uses

```ts
export async function createMemoryStore(
  memoryStore: string,
  directories: readonly string[] = [],
  options: StoreOptions & { brainstorm?: true } = {},
): Promise<CreatedMemoryStore>
```

Idempotent: creates the memory_store with its parents, declares `directories` in addition to the declared ones.

- `brainstorm: true` marks the store in its marker; the mark is sticky, a later create without it keeps it

**`listMemories`** · `ts/store/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/read.ts`](store/read.ts.md#interface-listMemories)

**`listMemories`** · `ts/store/read.ts:102-141` · function · ×1 files · ×1 uses

```ts
export async function listMemories(memoryStore = "", path = "", options: StoreOptions = {}): Promise<MemoryListing>
```

**`readMemories`** · `ts/store/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/read.ts`](store/read.ts.md#interface-readMemories)

**`readMemories`** · `ts/store/read.ts:229-239` · function · ×1 files · ×1 uses

```ts
export async function readMemories(
  memoryStore: string,
  paths: readonly string[],
  options: StoreOptions & { ids?: boolean } = {},
): Promise<string>
```

**`renderList`** · `ts/store/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/read.ts`](store/read.ts.md#interface-renderList)

**`renderList`** · `ts/store/read.ts:143-170` · function · ×1 files · ×1 uses

```ts
export function renderList(listing: MemoryListing): string
```
