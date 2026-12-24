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
| [`MemoryFact`](#interface-MemoryFact) | interface | ×3 | ×2 |  | `packages/memory-store/ts/store/memory.ts:17-25` |
| [`MemoryFile`](#interface-MemoryFile) | interface | ×2 | ×6 | A memory file as parsed: further top-level keys of other tools are kept. | `packages/memory-store/ts/store/memory.ts:28-32` |
| [`loadMemory`](#interface-loadMemory) | function | ×2 | ×3 | The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file. | `packages/memory-store/ts/store/memory.ts:71-98` |
| [`timestamp`](#interface-timestamp) | function | ×2 | ×2 | UTC `YYYY-MM-DDTHH:MM:SSZ` of `date` (default now), fractions cut off. | `packages/memory-store/ts/store/memory.ts:35-37` |
| [`activeFacts`](#interface-activeFacts) | function | ×1 | ×3 | The facts without a truthy `retired`, newest `updated` first; ties keep the later fact first. | `packages/memory-store/ts/store/memory.ts:122-129` |
| [`dumpJson`](#interface-dumpJson) | function | ×1 | ×1 | `JSON.stringify(data, null, 2) + "\n"`. | `packages/memory-store/ts/store/memory.ts:101-103` |
| [`dumpMemory`](#interface-dumpMemory) | function | ×1 | ×1 | The file text of a memory in the stable key order of contract ts-store, fact `files`. | `packages/memory-store/ts/store/memory.ts:115-119` |
| [`newId`](#interface-newId) | function | ×1 | ×1 | A fresh id, unique against `facts`; `randomId(length)` draws one candidate. | `packages/memory-store/ts/store/memory.ts:144-152` |
| [`readStrictUtf8`](#interface-readStrictUtf8) | function | ×1 | ×1 | The file's text decoded as strict UTF-8, BOM kept; file-system errors are thrown as they are. | `packages/memory-store/ts/store/memory.ts:40-47` |
| [`withoutRetired`](#interface-withoutRetired) | function | ×1 | ×1 | `memory` with only its live facts, without the legacy keys: the form a write leaves. | `packages/memory-store/ts/store/memory.ts:132-137` |
| [`FACT_KEYS`](#interface-FACT_KEYS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/store/memory.ts:12` |

<a id="interface-MemoryFact"></a>

**`MemoryFact`** · `packages/memory-store/ts/store/memory.ts:17-25` · interface · ×3 files · ×2 uses

```ts
export interface MemoryFact
```

<a id="interface-MemoryFile"></a>

**`MemoryFile`** · `packages/memory-store/ts/store/memory.ts:28-32` · interface · ×2 files · ×6 uses

```ts
export interface MemoryFile
```

A memory file as parsed: further top-level keys of other tools are kept.

<a id="interface-loadMemory"></a>

**`loadMemory`** · `packages/memory-store/ts/store/memory.ts:71-98` · function · ×2 files · ×3 uses

```ts
export async function loadMemory(file: string): Promise<MemoryFile | null>
```

The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file.

<a id="interface-timestamp"></a>

**`timestamp`** · `packages/memory-store/ts/store/memory.ts:35-37` · function · ×2 files · ×2 uses

```ts
export function timestamp(date: Date = new Date()): string
```

UTC `YYYY-MM-DDTHH:MM:SSZ` of `date` (default now), fractions cut off.

<a id="interface-activeFacts"></a>

**`activeFacts`** · `packages/memory-store/ts/store/memory.ts:122-129` · function · ×1 files · ×3 uses

```ts
export function activeFacts(memory: MemoryFile): MemoryFact[]
```

The facts without a truthy `retired`, newest `updated` first; ties keep the later fact first.

<a id="interface-dumpJson"></a>

**`dumpJson`** · `packages/memory-store/ts/store/memory.ts:101-103` · function · ×1 files · ×1 uses

```ts
export function dumpJson(data: unknown): string
```

`JSON.stringify(data, null, 2) + "\n"`.

<a id="interface-dumpMemory"></a>

**`dumpMemory`** · `packages/memory-store/ts/store/memory.ts:115-119` · function · ×1 files · ×1 uses

```ts
export function dumpMemory(memory: MemoryFile): string
```

The file text of a memory in the stable key order of contract ts-store, fact `files`.

<a id="interface-newId"></a>

**`newId`** · `packages/memory-store/ts/store/memory.ts:144-152` · function · ×1 files · ×1 uses

```ts
export function newId(facts: readonly { id: string }[], randomId: (length: number) => string = randomAlphabetId): string
```

A fresh id, unique against `facts`; `randomId(length)` draws one candidate.

<a id="interface-readStrictUtf8"></a>

**`readStrictUtf8`** · `packages/memory-store/ts/store/memory.ts:40-47` · function · ×1 files · ×1 uses

```ts
export async function readStrictUtf8(file: string): Promise<string>
```

The file's text decoded as strict UTF-8, BOM kept; file-system errors are thrown as they are.

<a id="interface-withoutRetired"></a>

**`withoutRetired`** · `packages/memory-store/ts/store/memory.ts:132-137` · function · ×1 files · ×1 uses

```ts
export function withoutRetired(memory: MemoryFile): MemoryFile
```

`memory` with only its live facts, without the legacy keys: the form a write leaves.

<a id="interface-FACT_KEYS"></a>

**`FACT_KEYS`** · `packages/memory-store/ts/store/memory.ts:12` · constant · ×0 files · ×0 uses

```ts
export const FACT_KEYS
```
