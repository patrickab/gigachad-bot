# `packages/memory-store/ts/store/memory.ts`

Defines the memory file format: strict parsing, stable JSON output, fact ids, timestamps and which facts are live.

A memory is one JSON file with a description and a list of facts. The store's readers and writers go through this file so that both agree on what a valid memory is; it knows nothing of roots, folders or locks.

Consumes:
- Memory files as strict UTF-8 JSON: an object with a string description (may be absent) and a facts list

Provides:
- A missing file reads as null, an invalid one throws `corrupt`, so callers can tell the two apart
- Stable output: known keys first, all others sorted, so unchanged data gives unchanged bytes
- Live facts newest `updated` first; on a tie the later fact comes first

Invariants:
- Fact ids are unique within one file; a duplicate makes the whole file corrupt
- Unknown keys of the file and of its facts survive a rewrite: other tools' data is kept

Facts:
- Older files still hold facts marked `retired`: reads ignore them and the next write drops them with their legacy keys
- Ids have 3 characters up to 2000 facts and at least 4 above, growing so that random draws find a free id

## Directory

- [`packages/memory-store/ts/store/`](../store.md)

## Imports

- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/store/index.ts`](index.ts.md)
- [`packages/memory-store/ts/store/read.ts`](read.ts.md)
- [`packages/memory-store/ts/store/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryFact`](#interface-MemoryFact) | interface | ×3 | ×2 |  | `packages/memory-store/ts/store/memory.ts:13-21` |
| [`MemoryFile`](#interface-MemoryFile) | interface | ×2 | ×6 | A memory file as parsed: further top-level keys of other tools are kept. | `packages/memory-store/ts/store/memory.ts:24-28` |
| [`loadMemory`](#interface-loadMemory) | function | ×2 | ×3 | The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file. | `packages/memory-store/ts/store/memory.ts:59-86` |
| [`timestamp`](#interface-timestamp) | function | ×2 | ×2 | UTC `YYYY-MM-DDTHH:MM:SSZ`, fractions cut off. | `packages/memory-store/ts/store/memory.ts:31-33` |
| [`activeFacts`](#interface-activeFacts) | function | ×1 | ×3 | The facts that are not retired, newest `updated` first; ties put the later fact first. | `packages/memory-store/ts/store/memory.ts:109-116` |
| [`dumpJson`](#interface-dumpJson) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/memory.ts:88-90` |
| [`dumpMemory`](#interface-dumpMemory) | function | ×1 | ×1 | The file text of a memory, keys in a stable order. | `packages/memory-store/ts/store/memory.ts:102-106` |
| [`newId`](#interface-newId) | function | ×1 | ×1 | A fresh id, unique against `facts`; `randomId(length)` draws one candidate. | `packages/memory-store/ts/store/memory.ts:131-139` |
| [`readStrictUtf8`](#interface-readStrictUtf8) | function | ×1 | ×1 | The file as strict UTF-8, BOM kept; invalid bytes throw corrupt, file-system errors pass unchanged. | `packages/memory-store/ts/store/memory.ts:36-43` |
| [`withoutRetired`](#interface-withoutRetired) | function | ×1 | ×1 | `memory` as a write leaves it: without retired facts and legacy keys. | `packages/memory-store/ts/store/memory.ts:119-124` |
| [`FACT_KEYS`](#interface-FACT_KEYS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/store/memory.ts:9` |

<a id="interface-MemoryFact"></a>

**`MemoryFact`** · `packages/memory-store/ts/store/memory.ts:13-21` · interface · ×3 files · ×2 uses

```ts
export interface MemoryFact
```

<a id="interface-MemoryFile"></a>

**`MemoryFile`** · `packages/memory-store/ts/store/memory.ts:24-28` · interface · ×2 files · ×6 uses

```ts
export interface MemoryFile
```

A memory file as parsed: further top-level keys of other tools are kept.

<a id="interface-loadMemory"></a>

**`loadMemory`** · `packages/memory-store/ts/store/memory.ts:59-86` · function · ×2 files · ×3 uses

```ts
export async function loadMemory(file: string): Promise<MemoryFile | null>
```

The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file.

<a id="interface-timestamp"></a>

**`timestamp`** · `packages/memory-store/ts/store/memory.ts:31-33` · function · ×2 files · ×2 uses

```ts
export function timestamp(date: Date = new Date()): string
```

UTC `YYYY-MM-DDTHH:MM:SSZ`, fractions cut off.

<a id="interface-activeFacts"></a>

**`activeFacts`** · `packages/memory-store/ts/store/memory.ts:109-116` · function · ×1 files · ×3 uses

```ts
export function activeFacts(memory: MemoryFile): MemoryFact[]
```

The facts that are not retired, newest `updated` first; ties put the later fact first.

<a id="interface-dumpJson"></a>

**`dumpJson`** · `packages/memory-store/ts/store/memory.ts:88-90` · function · ×1 files · ×1 uses

```ts
export function dumpJson(data: unknown): string
```

<a id="interface-dumpMemory"></a>

**`dumpMemory`** · `packages/memory-store/ts/store/memory.ts:102-106` · function · ×1 files · ×1 uses

```ts
export function dumpMemory(memory: MemoryFile): string
```

The file text of a memory, keys in a stable order.

<a id="interface-newId"></a>

**`newId`** · `packages/memory-store/ts/store/memory.ts:131-139` · function · ×1 files · ×1 uses

```ts
export function newId(facts: readonly { id: string }[], randomId: (length: number) => string = randomAlphabetId): string
```

A fresh id, unique against `facts`; `randomId(length)` draws one candidate.

<a id="interface-readStrictUtf8"></a>

**`readStrictUtf8`** · `packages/memory-store/ts/store/memory.ts:36-43` · function · ×1 files · ×1 uses

```ts
export async function readStrictUtf8(file: string): Promise<string>
```

The file as strict UTF-8, BOM kept; invalid bytes throw corrupt, file-system errors pass unchanged.

<a id="interface-withoutRetired"></a>

**`withoutRetired`** · `packages/memory-store/ts/store/memory.ts:119-124` · function · ×1 files · ×1 uses

```ts
export function withoutRetired(memory: MemoryFile): MemoryFile
```

`memory` as a write leaves it: without retired facts and legacy keys.

<a id="interface-FACT_KEYS"></a>

**`FACT_KEYS`** · `packages/memory-store/ts/store/memory.ts:9` · constant · ×0 files · ×0 uses

```ts
export const FACT_KEYS
```
