# `packages/memory-store/ts/store/memory.ts`

Defines the memory file format: strict parsing, stable JSON output, fact ids, timestamps and the order of facts.

A memory is one JSON file with a description and a list of facts. The store's readers and writers go through this file so that both agree on what a valid memory is; it knows nothing of roots, folders or locks.

Consumes:
- Memory files as strict UTF-8 JSON: an object with a string description (may be absent) and a facts list

Provides:
- A missing file reads as null, an invalid one throws `corrupt`, so callers can tell the two apart
- Stable output: known keys first, all others sorted, so unchanged data gives unchanged bytes
- Facts newest `updated` first; on a tie the later fact comes first

Invariants:
- Fact ids are unique within one file; a duplicate makes the whole file corrupt
- Unknown keys of the file and of its facts survive a rewrite: other tools' data is kept

Facts:
- A `retired` or `superseded_by` key on a fact has no meaning: it is kept like any unknown key and the fact is read as any other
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
| [`MemoryFact`](#interface-MemoryFact) | interface | ×3 | ×2 |  | `packages/memory-store/ts/store/memory.ts:11-17` |
| [`MemoryFile`](#interface-MemoryFile) | interface | ×2 | ×6 | A memory file as parsed: further top-level keys of other tools are kept. | `packages/memory-store/ts/store/memory.ts:20-24` |
| [`loadMemory`](#interface-loadMemory) | function | ×2 | ×3 | The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file. | `packages/memory-store/ts/store/memory.ts:55-82` |
| [`timestamp`](#interface-timestamp) | function | ×2 | ×2 | UTC `YYYY-MM-DDTHH:MM:SSZ`, fractions cut off. | `packages/memory-store/ts/store/memory.ts:27-29` |
| [`dumpJson`](#interface-dumpJson) | function | ×1 | ×1 |  | `packages/memory-store/ts/store/memory.ts:84-86` |
| [`dumpMemory`](#interface-dumpMemory) | function | ×1 | ×1 | The file text of a memory, keys in a stable order. | `packages/memory-store/ts/store/memory.ts:98-102` |
| [`factsNewestFirst`](#interface-factsNewestFirst) | function | ×1 | ×2 | The facts, newest `updated` first; ties put the later fact first. | `packages/memory-store/ts/store/memory.ts:105-112` |
| [`newId`](#interface-newId) | function | ×1 | ×1 | A fresh id, unique against `facts`; `randomId(length)` draws one candidate. | `packages/memory-store/ts/store/memory.ts:119-127` |
| [`readStrictUtf8`](#interface-readStrictUtf8) | function | ×1 | ×1 | The file as strict UTF-8, BOM kept; invalid bytes throw corrupt, file-system errors pass unchanged. | `packages/memory-store/ts/store/memory.ts:32-39` |
| [`FACT_KEYS`](#interface-FACT_KEYS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/store/memory.ts:9` |

<a id="interface-MemoryFact"></a>

**`MemoryFact`** · `packages/memory-store/ts/store/memory.ts:11-17` · interface · ×3 files · ×2 uses

```ts
export interface MemoryFact
```

<a id="interface-MemoryFile"></a>

**`MemoryFile`** · `packages/memory-store/ts/store/memory.ts:20-24` · interface · ×2 files · ×6 uses

```ts
export interface MemoryFile
```

A memory file as parsed: further top-level keys of other tools are kept.

<a id="interface-loadMemory"></a>

**`loadMemory`** · `packages/memory-store/ts/store/memory.ts:55-82` · function · ×2 files · ×3 uses

```ts
export async function loadMemory(file: string): Promise<MemoryFile | null>
```

The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file.

<a id="interface-timestamp"></a>

**`timestamp`** · `packages/memory-store/ts/store/memory.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function timestamp(date: Date = new Date()): string
```

UTC `YYYY-MM-DDTHH:MM:SSZ`, fractions cut off.

<a id="interface-dumpJson"></a>

**`dumpJson`** · `packages/memory-store/ts/store/memory.ts:84-86` · function · ×1 files · ×1 uses

```ts
export function dumpJson(data: unknown): string
```

<a id="interface-dumpMemory"></a>

**`dumpMemory`** · `packages/memory-store/ts/store/memory.ts:98-102` · function · ×1 files · ×1 uses

```ts
export function dumpMemory(memory: MemoryFile): string
```

The file text of a memory, keys in a stable order.

<a id="interface-factsNewestFirst"></a>

**`factsNewestFirst`** · `packages/memory-store/ts/store/memory.ts:105-112` · function · ×1 files · ×2 uses

```ts
export function factsNewestFirst(memory: MemoryFile): MemoryFact[]
```

The facts, newest `updated` first; ties put the later fact first.

<a id="interface-newId"></a>

**`newId`** · `packages/memory-store/ts/store/memory.ts:119-127` · function · ×1 files · ×1 uses

```ts
export function newId(facts: readonly { id: string }[], randomId: (length: number) => string = randomAlphabetId): string
```

A fresh id, unique against `facts`; `randomId(length)` draws one candidate.

<a id="interface-readStrictUtf8"></a>

**`readStrictUtf8`** · `packages/memory-store/ts/store/memory.ts:32-39` · function · ×1 files · ×1 uses

```ts
export async function readStrictUtf8(file: string): Promise<string>
```

The file as strict UTF-8, BOM kept; invalid bytes throw corrupt, file-system errors pass unchanged.

<a id="interface-FACT_KEYS"></a>

**`FACT_KEYS`** · `packages/memory-store/ts/store/memory.ts:9` · constant · ×0 files · ×0 uses

```ts
export const FACT_KEYS
```
