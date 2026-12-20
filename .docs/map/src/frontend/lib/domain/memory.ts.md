# `src/frontend/lib/domain/memory.ts`

Shapes of the memory-store REST API (`/api/memory`): memory_stores hold directories, memories (fact lists) and…

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../client/generated/openapi.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryPage.tsx`](../../features/memory/MemoryPage.tsx.md)
- [`src/frontend/features/memory/memoryUtils.ts`](../../features/memory/memoryUtils.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](../client/api/memory.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Fact`](#interface-Fact) | type | ×3 | ×5 | An active fact of a memory; `updated` narrowed to non-null, as the memory views sort by it (the schema allows null). | `src/frontend/lib/domain/memory.ts:20` |
| [`MemoryListing`](#interface-MemoryListing) | type | ×2 | ×2 | One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative. | `src/frontend/lib/domain/memory.ts:17` |
| [`MemoryOp`](#interface-MemoryOp) | type | ×2 | ×2 | One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's… | `src/frontend/lib/domain/memory.ts:26-31` |
| [`MemoryOpResult`](#interface-MemoryOpResult) | type | ×2 | ×2 | Outcome of one op, in batch order; `id` is the new fact's id for add and update. | `src/frontend/lib/domain/memory.ts:34` |
| [`MemoryRead`](#interface-MemoryRead) | type | ×2 | ×3 | A memory's description and facts (`kind: "memory"`), or a document's text (`kind: "document"`). | `src/frontend/lib/domain/memory.ts:23` |
| [`DocumentEntry`](#interface-DocumentEntry) | type | ×0 | ×0 | A document in a listing: `path` is memory_store-relative and ends in `.md`. | `src/frontend/lib/domain/memory.ts:14` |
| [`MemoryEntry`](#interface-MemoryEntry) | type | ×0 | ×0 | A memory in a listing: `path` is memory_store-relative without extension, `error` marks a file the store could not read. | `src/frontend/lib/domain/memory.ts:11` |

<a id="interface-Fact"></a>

**`Fact`** · `src/frontend/lib/domain/memory.ts:20` · type · ×3 files · ×5 uses

```ts
export type Fact
```

An active fact of a memory; `updated` narrowed to non-null, as the memory views sort by it (the schema allows null).

<a id="interface-MemoryListing"></a>

**`MemoryListing`** · `src/frontend/lib/domain/memory.ts:17` · type · ×2 files · ×2 uses

```ts
export type MemoryListing
```

One level of a root or memory_store: `memory_stores` are root-relative, everything else memory_store-relative.

<a id="interface-MemoryOp"></a>

**`MemoryOp`** · `src/frontend/lib/domain/memory.ts:26-31` · type · ×2 files · ×2 uses

```ts
export type MemoryOp
```

One write of a batch. `update` replaces a fact under a new id, `retire` hides it, `describe` sets a memory's description.

<a id="interface-MemoryOpResult"></a>

**`MemoryOpResult`** · `src/frontend/lib/domain/memory.ts:34` · type · ×2 files · ×2 uses

```ts
export type MemoryOpResult
```

Outcome of one op, in batch order; `id` is the new fact's id for add and update.

<a id="interface-MemoryRead"></a>

**`MemoryRead`** · `src/frontend/lib/domain/memory.ts:23` · type · ×2 files · ×3 uses

```ts
export type MemoryRead
```

A memory's description and facts (`kind: "memory"`), or a document's text (`kind: "document"`).

<a id="interface-DocumentEntry"></a>

**`DocumentEntry`** · `src/frontend/lib/domain/memory.ts:14` · type · ×0 files · ×0 uses

```ts
export type DocumentEntry
```

A document in a listing: `path` is memory_store-relative and ends in `.md`.

<a id="interface-MemoryEntry"></a>

**`MemoryEntry`** · `src/frontend/lib/domain/memory.ts:11` · type · ×0 files · ×0 uses

```ts
export type MemoryEntry
```

A memory in a listing: `path` is memory_store-relative without extension, `error` marks a file the store could not read.
