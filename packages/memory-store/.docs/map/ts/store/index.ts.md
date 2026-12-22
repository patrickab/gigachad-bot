# `ts/store/index.ts`

Store surface: the public exports of the memory store API.

Re-exports the selected root, write and read functions and types of the store directory; memory.ts internals, paths helpers other than defaultRoot and StoreOptions stay private.

Consumes:
- ts/store/paths.ts
- ts/store/memory.ts
- ts/store/write.ts
- ts/store/read.ts

Provides:
- defaultRoot, StoreOptions, MemoryFact
- applyMemoryOps, createMemoryStore, MemoryOp, MemoryOpResult, CreatedMemoryStore
- listMemories, readDocument, readMemories, readMemory, renderList and listing types

## Directory

- [`ts/store/`](../store.md)

## Imports

- [`ts/store/memory.ts`](memory.ts.md)
- [`ts/store/paths.ts`](paths.ts.md)
- [`ts/store/read.ts`](read.ts.md)
- [`ts/store/write.ts`](write.ts.md)

## Imported by

- [`ts/cli/main.ts`](../cli/main.ts.md)
- [`ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryOpResult`](write.ts.md#interface-MemoryOpResult) | re-export | ×1 | ×1 | from ts/store/write.ts | `ts/store/index.ts:9` |
| [`applyMemoryOps`](write.ts.md#interface-applyMemoryOps) | re-export | ×1 | ×1 | from ts/store/write.ts | `ts/store/index.ts:5` |
| [`createMemoryStore`](write.ts.md#interface-createMemoryStore) | re-export | ×1 | ×1 | from ts/store/write.ts | `ts/store/index.ts:6` |
| [`listMemories`](read.ts.md#interface-listMemories) | re-export | ×1 | ×1 | from ts/store/read.ts | `ts/store/index.ts:12` |
| [`readMemories`](read.ts.md#interface-readMemories) | re-export | ×1 | ×1 | from ts/store/read.ts | `ts/store/index.ts:14` |
| [`renderList`](read.ts.md#interface-renderList) | re-export | ×1 | ×1 | from ts/store/read.ts | `ts/store/index.ts:16` |
| [`CreatedMemoryStore`](write.ts.md#interface-CreatedMemoryStore) | re-export | ×0 | ×0 | from ts/store/write.ts | `ts/store/index.ts:7` |
| [`DocumentEntry`](read.ts.md#interface-DocumentEntry) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:17` |
| [`LogEntry`](read.ts.md#interface-LogEntry) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:18` |
| [`Memory`](read.ts.md#interface-Memory) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:19` |
| [`MemoryEntry`](read.ts.md#interface-MemoryEntry) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:20` |
| [`MemoryFact`](memory.ts.md#interface-MemoryFact) | re-export | ×0 | ×0 | from ts/store/memory.ts | `ts/store/index.ts:3` |
| [`MemoryListing`](read.ts.md#interface-MemoryListing) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:21` |
| [`MemoryOp`](write.ts.md#interface-MemoryOp) | re-export | ×0 | ×0 | from ts/store/write.ts | `ts/store/index.ts:8` |
| [`StoreOptions`](paths.ts.md#interface-StoreOptions) | re-export | ×0 | ×0 | from ts/store/paths.ts | `ts/store/index.ts:2` |
| [`defaultRoot`](paths.ts.md#interface-defaultRoot) | re-export | ×0 | ×0 | from ts/store/paths.ts | `ts/store/index.ts:2` |
| [`readDocument`](read.ts.md#interface-readDocument) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:13` |
| [`readMemory`](read.ts.md#interface-readMemory) | re-export | ×0 | ×0 | from ts/store/read.ts | `ts/store/index.ts:15` |

<a id="interface-MemoryOpResult"></a>

**`MemoryOpResult`** · `ts/store/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/write.ts`](write.ts.md#interface-MemoryOpResult)

<a id="interface-applyMemoryOps"></a>

**`applyMemoryOps`** · `ts/store/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/write.ts`](write.ts.md#interface-applyMemoryOps)

<a id="interface-createMemoryStore"></a>

**`createMemoryStore`** · `ts/store/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/write.ts`](write.ts.md#interface-createMemoryStore)

<a id="interface-listMemories"></a>

**`listMemories`** · `ts/store/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-listMemories)

<a id="interface-readMemories"></a>

**`readMemories`** · `ts/store/index.ts:14` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-readMemories)

<a id="interface-renderList"></a>

**`renderList`** · `ts/store/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-renderList)

<a id="interface-CreatedMemoryStore"></a>

**`CreatedMemoryStore`** · `ts/store/index.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/write.ts`](write.ts.md#interface-CreatedMemoryStore)

<a id="interface-DocumentEntry"></a>

**`DocumentEntry`** · `ts/store/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-DocumentEntry)

<a id="interface-LogEntry"></a>

**`LogEntry`** · `ts/store/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-LogEntry)

<a id="interface-Memory"></a>

**`Memory`** · `ts/store/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-Memory)

<a id="interface-MemoryEntry"></a>

**`MemoryEntry`** · `ts/store/index.ts:20` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-MemoryEntry)

<a id="interface-MemoryFact"></a>

**`MemoryFact`** · `ts/store/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/memory.ts`](memory.ts.md#interface-MemoryFact)

<a id="interface-MemoryListing"></a>

**`MemoryListing`** · `ts/store/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-MemoryListing)

<a id="interface-MemoryOp"></a>

**`MemoryOp`** · `ts/store/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/write.ts`](write.ts.md#interface-MemoryOp)

<a id="interface-StoreOptions"></a>

**`StoreOptions`** · `ts/store/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/paths.ts`](paths.ts.md#interface-StoreOptions)

<a id="interface-defaultRoot"></a>

**`defaultRoot`** · `ts/store/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/paths.ts`](paths.ts.md#interface-defaultRoot)

<a id="interface-readDocument"></a>

**`readDocument`** · `ts/store/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-readDocument)

<a id="interface-readMemory"></a>

**`readMemory`** · `ts/store/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`ts/store/read.ts`](read.ts.md#interface-readMemory)
