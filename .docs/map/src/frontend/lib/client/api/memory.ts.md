# `src/frontend/lib/client/api/memory.ts`

Memory-store routes: list a level, read a memory or document, apply a batch of ops; typed by the backend's schema…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/memory.ts`](../../domain/memory.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readMemory`](#interface-readMemory) | function | ×2 | ×2 | A memory's description and active facts, or a document's text when `path` ends in `.md`. | `src/frontend/lib/client/api/memory.ts:12-16` |
| [`applyMemoryOps`](#interface-applyMemoryOps) | function | ×1 | ×1 | Apply `ops` in order; a failing op is reported in its result and the others still apply. | `src/frontend/lib/client/api/memory.ts:19-22` |
| [`listMemories`](#interface-listMemories) | function | ×1 | ×3 | Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store. | `src/frontend/lib/client/api/memory.ts:6-9` |

<a id="interface-readMemory"></a>

**`readMemory`** · `src/frontend/lib/client/api/memory.ts:12-16` · function · ×2 files · ×2 uses

```ts
export async function readMemory(memoryStore: string, path: string): Promise<MemoryRead>
```

A memory's description and active facts, or a document's text when `path` ends in `.md`.

<a id="interface-applyMemoryOps"></a>

**`applyMemoryOps`** · `src/frontend/lib/client/api/memory.ts:19-22` · function · ×1 files · ×1 uses

```ts
export async function applyMemoryOps(memoryStore: string, ops: MemoryOp[]): Promise<MemoryOpResult[]>
```

Apply `ops` in order; a failing op is reported in its result and the others still apply.

<a id="interface-listMemories"></a>

**`listMemories`** · `src/frontend/lib/client/api/memory.ts:6-9` · function · ×1 files · ×3 uses

```ts
export async function listMemories(memoryStore = "", path = ""): Promise<MemoryListing>
```

Top-level memory_stores of the root when `memoryStore` is empty, else one level of that memory_store.
