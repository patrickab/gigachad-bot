# `packages/memory-store/ts/store/read.ts`

Lists and reads memory stores: their memories, documents and logs, as data or as text for agents.

Consumes:
- The store layout on disk: marker files, declared directories, `.json` memories, `.md` documents and `.jsonl` logs

Provides:
- Listings of a root, a store or a directory below it, with a text rendering
- One memory as data, or several memories and documents joined into one text

Invariants:
- Takes no lock and writes nothing

Facts:
- A document is read only through the read of several paths; the single read refuses it as `invalid_path`
- Reading several paths shows the error code and message of a bad, missing or corrupt path in its section instead of failing; a file-system error other than a missing file still fails the whole call
- Reading several paths does not check that a directory is declared, while the single read does
- A corrupt memory stays in a listing, marked `corrupt`, instead of failing it
- A declared directory missing on disk lists as empty; a missing deeper folder is `not_found`
- Without a store the listing walks folders but does not descend into the stores it finds

## Directory

- [`packages/memory-store/ts/store/`](../store.md)

## Imports

- [`packages/memory-store/ts/store/memory.ts`](memory.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/store/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listMemories`](#interface-listMemories) | function | ×2 | ×1 |  | `packages/memory-store/ts/store/read.ts:102-141` |
| [`readMemories`](#interface-readMemories) | function | ×2 | ×1 |  | `packages/memory-store/ts/store/read.ts:229-239` |
| [`renderList`](#interface-renderList) | function | ×2 | ×1 |  | `packages/memory-store/ts/store/read.ts:143-170` |
| [`DocumentEntry`](#interface-DocumentEntry) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:24` |
| [`LogEntry`](#interface-LogEntry) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:25` |
| [`Memory`](#interface-Memory) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:22` |
| [`MemoryEntry`](#interface-MemoryEntry) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:23` |
| [`MemoryListing`](#interface-MemoryListing) | interface | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:26-33` |
| [`readDocument`](#interface-readDocument) | function | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:200-207` |
| [`readMemory`](#interface-readMemory) | function | ×1 | ×0 |  | `packages/memory-store/ts/store/read.ts:182-188` |

<a id="interface-listMemories"></a>

**`listMemories`** · `packages/memory-store/ts/store/read.ts:102-141` · function · ×2 files · ×1 uses

```ts
export async function listMemories(memoryStore = "", path = "", options: StoreOptions = {}): Promise<MemoryListing>
```

<a id="interface-readMemories"></a>

**`readMemories`** · `packages/memory-store/ts/store/read.ts:229-239` · function · ×2 files · ×1 uses

```ts
export async function readMemories(
  memoryStore: string,
  paths: readonly string[],
  options: StoreOptions & { ids?: boolean } = {},
): Promise<string>
```

<a id="interface-renderList"></a>

**`renderList`** · `packages/memory-store/ts/store/read.ts:143-170` · function · ×2 files · ×1 uses

```ts
export function renderList(listing: MemoryListing): string
```

<a id="interface-DocumentEntry"></a>

**`DocumentEntry`** · `packages/memory-store/ts/store/read.ts:24` · interface · ×1 files · ×0 uses

```ts
export interface DocumentEntry
```

<a id="interface-LogEntry"></a>

**`LogEntry`** · `packages/memory-store/ts/store/read.ts:25` · interface · ×1 files · ×0 uses

```ts
export interface LogEntry
```

<a id="interface-Memory"></a>

**`Memory`** · `packages/memory-store/ts/store/read.ts:22` · interface · ×1 files · ×0 uses

```ts
export interface Memory
```

<a id="interface-MemoryEntry"></a>

**`MemoryEntry`** · `packages/memory-store/ts/store/read.ts:23` · interface · ×1 files · ×0 uses

```ts
export interface MemoryEntry
```

<a id="interface-MemoryListing"></a>

**`MemoryListing`** · `packages/memory-store/ts/store/read.ts:26-33` · interface · ×1 files · ×0 uses

```ts
export interface MemoryListing
```

<a id="interface-readDocument"></a>

**`readDocument`** · `packages/memory-store/ts/store/read.ts:200-207` · function · ×1 files · ×0 uses

```ts
export async function readDocument(memoryStore: string, path: string, options: StoreOptions = {}): Promise<string>
```

<a id="interface-readMemory"></a>

**`readMemory`** · `packages/memory-store/ts/store/read.ts:182-188` · function · ×1 files · ×0 uses

```ts
export async function readMemory(memoryStore: string, path: string, options: StoreOptions = {}): Promise<Memory>
```
