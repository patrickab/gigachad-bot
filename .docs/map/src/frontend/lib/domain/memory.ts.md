# `src/frontend/lib/domain/memory.ts`

Shapes of the memory-store REST API (`/api/memory`): memory_stores hold directories, memories (fact lists) and…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/features/memory/MemoryPage.tsx`](../../features/memory/MemoryPage.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](../../features/memory/memoryUtils.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/lib/backend/api/memory.ts`](../backend/api/memory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Fact`](#interface-Fact) | interface | ×3 | ×5 | An active fact of a memory. | `src/frontend/lib/domain/memory.ts:28-33` |
| [`MemoryListing`](#interface-MemoryListing) | interface | ×2 | ×3 | One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative. | `src/frontend/lib/domain/memory.ts:20-25` |
| [`MemoryOp`](#interface-MemoryOp) | type | ×2 | ×2 | One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's… | `src/frontend/lib/domain/memory.ts:40-45` |
| [`MemoryOpResult`](#interface-MemoryOpResult) | type | ×2 | ×3 | Outcome of one op, in batch order; `id` is the new fact's id for add and update. | `src/frontend/lib/domain/memory.ts:48-50` |
| [`MemoryRead`](#interface-MemoryRead) | type | ×2 | ×3 |  | `src/frontend/lib/domain/memory.ts:35-37` |
| [`DocumentEntry`](#interface-DocumentEntry) | interface | ×0 | ×0 | A document in a listing: `path` is memory_store-relative and ends in `.md`. | `src/frontend/lib/domain/memory.ts:13-17` |
| [`MemoryEntry`](#interface-MemoryEntry) | interface | ×0 | ×0 | A memory in a listing: `path` is memory_store-relative without extension, `error` marks a file the store could not read. | `src/frontend/lib/domain/memory.ts:4-10` |

<a id="interface-Fact"></a>

**`Fact`** · `src/frontend/lib/domain/memory.ts:28-33` · interface · ×3 files · ×5 uses

```ts
export interface Fact
```

An active fact of a memory.

<a id="interface-MemoryListing"></a>

**`MemoryListing`** · `src/frontend/lib/domain/memory.ts:20-25` · interface · ×2 files · ×3 uses

```ts
export interface MemoryListing
```

One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative.

<a id="interface-MemoryOp"></a>

**`MemoryOp`** · `src/frontend/lib/domain/memory.ts:40-45` · type · ×2 files · ×2 uses

```ts
export type MemoryOp
```

One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's description.

<a id="interface-MemoryOpResult"></a>

**`MemoryOpResult`** · `src/frontend/lib/domain/memory.ts:48-50` · type · ×2 files · ×3 uses

```ts
export type MemoryOpResult
```

Outcome of one op, in batch order; `id` is the new fact's id for add and update.

<a id="interface-MemoryRead"></a>

**`MemoryRead`** · `src/frontend/lib/domain/memory.ts:35-37` · type · ×2 files · ×3 uses

```ts
export type MemoryRead
```

<a id="interface-DocumentEntry"></a>

**`DocumentEntry`** · `src/frontend/lib/domain/memory.ts:13-17` · interface · ×0 files · ×0 uses

```ts
export interface DocumentEntry
```

A document in a listing: `path` is memory_store-relative and ends in `.md`.

<a id="interface-MemoryEntry"></a>

**`MemoryEntry`** · `src/frontend/lib/domain/memory.ts:4-10` · interface · ×0 files · ×0 uses

```ts
export interface MemoryEntry
```

A memory in a listing: `path` is memory_store-relative without extension, `error` marks a file the store could not read.
