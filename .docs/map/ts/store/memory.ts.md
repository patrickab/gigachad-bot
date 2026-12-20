# `ts/store/memory.ts`

The memory file format: strict loading, stable dump, active facts, ids and timestamps.

Reads a memory JSON file as strict UTF-8 and validates it (string description, facts with unique string id and text, string-or-null timestamps), throwing corrupt otherwise. Dumps in a stable key order, picks active facts newest first, makes unique short random ids. Knows nothing of stores, roots or locks.

Consumes:
- ts/util.ts (MemoryStoreError)
- node:crypto randomInt

Provides:
- loadMemory, readStrictUtf8, dumpMemory, dumpJson, activeFacts, withoutRetired, newId, timestamp, FACT_KEYS, MemoryFact, MemoryFile

Invariants:
- loadMemory returns null for ENOENT, EISDIR and ENOTDIR, throws corrupt for invalid UTF-8, JSON or shape
- Facts with a truthy legacy `retired` are ignored; withoutRetired drops them and the legacy keys retired and superseded_by on write
- activeFacts sorts by updated descending, ties keep the later fact first
- Fact keys dump in order id, text, created, updated, then others sorted; top level description, facts first
- Ids are 3 chars (4 above 2000 facts), growing so the space is at least twice the fact count; alphabet 0-9a-z

## Directory

- [`ts/store/`](../store.md)

## Imports

- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/store/index.ts`](index.ts.md)
- [`ts/store/read.ts`](read.ts.md)
- [`ts/store/write.ts`](write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MemoryFact`](#interface-MemoryFact) | interface | ×3 | ×2 |  | `ts/store/memory.ts:17-25` |
| [`MemoryFile`](#interface-MemoryFile) | interface | ×2 | ×6 | A memory file as parsed: further top-level keys of other tools are kept. | `ts/store/memory.ts:28-32` |
| [`loadMemory`](#interface-loadMemory) | function | ×2 | ×3 | The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file. | `ts/store/memory.ts:71-98` |
| [`timestamp`](#interface-timestamp) | function | ×2 | ×2 | UTC `YYYY-MM-DDTHH:MM:SSZ` of `date` (default now), fractions cut off. | `ts/store/memory.ts:35-37` |
| [`activeFacts`](#interface-activeFacts) | function | ×1 | ×3 | The facts without a truthy `retired`, newest `updated` first; ties keep the later fact first. | `ts/store/memory.ts:122-129` |
| [`dumpJson`](#interface-dumpJson) | function | ×1 | ×1 | `JSON.stringify(data, null, 2) + "\n"`. | `ts/store/memory.ts:101-103` |
| [`dumpMemory`](#interface-dumpMemory) | function | ×1 | ×1 | The file text of a memory in the stable key order of contract ts-store, fact `files`. | `ts/store/memory.ts:115-119` |
| [`newId`](#interface-newId) | function | ×1 | ×1 | A fresh id, unique against `facts`; `randomId(length)` draws one candidate. | `ts/store/memory.ts:144-152` |
| [`readStrictUtf8`](#interface-readStrictUtf8) | function | ×1 | ×1 | The file's text decoded as strict UTF-8, BOM kept; file-system errors are thrown as they are. | `ts/store/memory.ts:40-47` |
| [`withoutRetired`](#interface-withoutRetired) | function | ×1 | ×1 | `memory` with only its live facts, without the legacy keys: the form a write leaves. | `ts/store/memory.ts:132-137` |
| [`FACT_KEYS`](#interface-FACT_KEYS) | constant | ×0 | ×0 |  | `ts/store/memory.ts:12` |

<a id="interface-MemoryFact"></a>

**`MemoryFact`** · `ts/store/memory.ts:17-25` · interface · ×3 files · ×2 uses

```ts
export interface MemoryFact
```

<a id="interface-MemoryFile"></a>

**`MemoryFile`** · `ts/store/memory.ts:28-32` · interface · ×2 files · ×6 uses

```ts
export interface MemoryFile
```

A memory file as parsed: further top-level keys of other tools are kept.

<a id="interface-loadMemory"></a>

**`loadMemory`** · `ts/store/memory.ts:71-98` · function · ×2 files · ×3 uses

```ts
export async function loadMemory(file: string): Promise<MemoryFile | null>
```

The parsed, checked memory; null when the file is missing; throws corrupt on an invalid file.

<a id="interface-timestamp"></a>

**`timestamp`** · `ts/store/memory.ts:35-37` · function · ×2 files · ×2 uses

```ts
export function timestamp(date: Date = new Date()): string
```

UTC `YYYY-MM-DDTHH:MM:SSZ` of `date` (default now), fractions cut off.

<a id="interface-activeFacts"></a>

**`activeFacts`** · `ts/store/memory.ts:122-129` · function · ×1 files · ×3 uses

```ts
export function activeFacts(memory: MemoryFile): MemoryFact[]
```

The facts without a truthy `retired`, newest `updated` first; ties keep the later fact first.

<a id="interface-dumpJson"></a>

**`dumpJson`** · `ts/store/memory.ts:101-103` · function · ×1 files · ×1 uses

```ts
export function dumpJson(data: unknown): string
```

`JSON.stringify(data, null, 2) + "\n"`.

<a id="interface-dumpMemory"></a>

**`dumpMemory`** · `ts/store/memory.ts:115-119` · function · ×1 files · ×1 uses

```ts
export function dumpMemory(memory: MemoryFile): string
```

The file text of a memory in the stable key order of contract ts-store, fact `files`.

<a id="interface-newId"></a>

**`newId`** · `ts/store/memory.ts:144-152` · function · ×1 files · ×1 uses

```ts
export function newId(facts: readonly { id: string }[], randomId: (length: number) => string = randomAlphabetId): string
```

A fresh id, unique against `facts`; `randomId(length)` draws one candidate.

<a id="interface-readStrictUtf8"></a>

**`readStrictUtf8`** · `ts/store/memory.ts:40-47` · function · ×1 files · ×1 uses

```ts
export async function readStrictUtf8(file: string): Promise<string>
```

The file's text decoded as strict UTF-8, BOM kept; file-system errors are thrown as they are.

<a id="interface-withoutRetired"></a>

**`withoutRetired`** · `ts/store/memory.ts:132-137` · function · ×1 files · ×1 uses

```ts
export function withoutRetired(memory: MemoryFile): MemoryFile
```

`memory` with only its live facts, without the legacy keys: the form a write leaves.

<a id="interface-FACT_KEYS"></a>

**`FACT_KEYS`** · `ts/store/memory.ts:12` · constant · ×0 files · ×0 uses

```ts
export const FACT_KEYS
```
