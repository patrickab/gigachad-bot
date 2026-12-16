# `src/frontend/lib/backend/api/memory.ts`

Memory-store routes: list a level, read a memory or document, apply a batch of ops.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../domain/memory.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readMemory`](#interface-readMemory) | function | ×2 | ×2 | A memory's description and active facts, or a document's text when `path` ends in `.md`. | `src/frontend/lib/backend/api/memory.ts:12-14` |
| [`applyMemoryOps`](#interface-applyMemoryOps) | function | ×1 | ×1 | Apply `ops` in order; a failing op is reported in its result and the others still apply. | `src/frontend/lib/backend/api/memory.ts:17-20` |
| [`listMemories`](#interface-listMemories) | function | ×1 | ×3 | Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. | `src/frontend/lib/backend/api/memory.ts:7-9` |

<a id="interface-readMemory"></a>

**`readMemory`** · `src/frontend/lib/backend/api/memory.ts:12-14` · function · ×2 files · ×2 uses

```ts
export async function readMemory(memoryStore: string, path: string): Promise<MemoryRead>
```

A memory's description and active facts, or a document's text when `path` ends in `.md`.

<a id="interface-applyMemoryOps"></a>

**`applyMemoryOps`** · `src/frontend/lib/backend/api/memory.ts:17-20` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]>
```

Apply `ops` in order; a failing op is reported in its result and the others still apply.

<a id="interface-listMemories"></a>

**`listMemories`** · `src/frontend/lib/backend/api/memory.ts:7-9` · function · ×1 files · ×3 uses

```ts
export async function listMemories(memoryStore = "", path = ""): Promise<MemoryListing>
```

Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store.
