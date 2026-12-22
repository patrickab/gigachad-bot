# `ts/store/read.ts`

Read-only listing and reading of memory_stores, memories and documents, with text rendering.

Lists memory_stores below the root, and memories, documents and logs inside a store or declared directory; reads one memory or document structured, or renders several as text. Takes no lock and writes nothing. Used by the CLI ls and read commands and by library consumers.

Consumes:
- ts/store/paths.ts
- ts/store/memory.ts
- ts/util.ts

Provides:
- listMemories, renderList, readMemory, readDocument, readMemories
- Types Memory, MemoryEntry, DocumentEntry, LogEntry, MemoryListing

Invariants:
- readMemory returns active facts newest first; only not_found means a missing memory or document
- readMemories renders per-path errors inline as `## <path> — <code>: <message>` instead of throwing
- A corrupt memory in a listing appears with error corrupt rather than failing the listing
- Listing skips dot-names; files ending .json are memories, .md documents, .jsonl logs (size and mtime only)
- Listing without a store descends depth-first but not into memory_stores

## Directory

- [`ts/store/`](../store.md)

## Imports

- [`ts/store/memory.ts`](memory.ts.md)
- [`ts/store/paths.ts`](paths.ts.md)
- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/store/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listMemories`](#interface-listMemories) | function | ×2 | ×1 |  | `ts/store/read.ts:102-141` |
| [`readMemories`](#interface-readMemories) | function | ×2 | ×1 |  | `ts/store/read.ts:229-239` |
| [`renderList`](#interface-renderList) | function | ×2 | ×1 |  | `ts/store/read.ts:143-170` |
| [`DocumentEntry`](#interface-DocumentEntry) | interface | ×1 | ×0 |  | `ts/store/read.ts:24` |
| [`LogEntry`](#interface-LogEntry) | interface | ×1 | ×0 |  | `ts/store/read.ts:25` |
| [`Memory`](#interface-Memory) | interface | ×1 | ×0 |  | `ts/store/read.ts:22` |
| [`MemoryEntry`](#interface-MemoryEntry) | interface | ×1 | ×0 |  | `ts/store/read.ts:23` |
| [`MemoryListing`](#interface-MemoryListing) | interface | ×1 | ×0 |  | `ts/store/read.ts:26-33` |
| [`readDocument`](#interface-readDocument) | function | ×1 | ×0 |  | `ts/store/read.ts:200-207` |
| [`readMemory`](#interface-readMemory) | function | ×1 | ×0 |  | `ts/store/read.ts:182-188` |

<a id="interface-listMemories"></a>

**`listMemories`** · `ts/store/read.ts:102-141` · function · ×2 files · ×1 uses

```ts
export async function listMemories(memoryStore = "", path = "", options: StoreOptions = {}): Promise<MemoryListing>
```

<a id="interface-readMemories"></a>

**`readMemories`** · `ts/store/read.ts:229-239` · function · ×2 files · ×1 uses

```ts
export async function readMemories(
  memoryStore: string,
  paths: readonly string[],
  options: StoreOptions & { ids?: boolean } = {},
): Promise<string>
```

<a id="interface-renderList"></a>

**`renderList`** · `ts/store/read.ts:143-170` · function · ×2 files · ×1 uses

```ts
export function renderList(listing: MemoryListing): string
```

<a id="interface-DocumentEntry"></a>

**`DocumentEntry`** · `ts/store/read.ts:24` · interface · ×1 files · ×0 uses

```ts
export interface DocumentEntry
```

<a id="interface-LogEntry"></a>

**`LogEntry`** · `ts/store/read.ts:25` · interface · ×1 files · ×0 uses

```ts
export interface LogEntry
```

<a id="interface-Memory"></a>

**`Memory`** · `ts/store/read.ts:22` · interface · ×1 files · ×0 uses

```ts
export interface Memory
```

<a id="interface-MemoryEntry"></a>

**`MemoryEntry`** · `ts/store/read.ts:23` · interface · ×1 files · ×0 uses

```ts
export interface MemoryEntry
```

<a id="interface-MemoryListing"></a>

**`MemoryListing`** · `ts/store/read.ts:26-33` · interface · ×1 files · ×0 uses

```ts
export interface MemoryListing
```

<a id="interface-readDocument"></a>

**`readDocument`** · `ts/store/read.ts:200-207` · function · ×1 files · ×0 uses

```ts
export async function readDocument(memoryStore: string, path: string, options: StoreOptions = {}): Promise<string>
```

<a id="interface-readMemory"></a>

**`readMemory`** · `ts/store/read.ts:182-188` · function · ×1 files · ×0 uses

```ts
export async function readMemory(memoryStore: string, path: string, options: StoreOptions = {}): Promise<Memory>
```
