# `src/frontend/lib/perf/records.ts`

The bounded buffer of the page's performance records, which wait here to be sent. Import only types of the data layer:…

## Directory

- [`src/frontend/lib/perf/`](../perf.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/perf/recording.ts`](recording.ts.md)
- [`src/frontend/lib/perf/view.ts`](view.ts.md)

## Imported by

- [`src/frontend/lib/perf/interactions.ts`](interactions.ts.md)
- [`src/frontend/lib/perf/sending.ts`](sending.ts.md)
- [`src/frontend/lib/perf/smoothness.ts`](smoothness.ts.md)
- [`src/frontend/lib/perf/streamMessages.ts`](streamMessages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`addPageRecord`](#interface-addPageRecord) | function | ×2 | ×2 | Add a record of an event that ended now; its detail gets what is in front now, where it does not say so itself. Leave… | `src/frontend/lib/perf/records.ts:36-40` |
| [`bufferRecord`](#interface-bufferRecord) | function | ×2 | ×3 | Add a record; a full buffer drops its oldest one. | `src/frontend/lib/perf/records.ts:43-47` |
| [`RecordContent`](#interface-RecordContent) | type | ×1 | ×2 |  | `src/frontend/lib/perf/records.ts:7` |
| [`hasRecords`](#interface-hasRecords) | function | ×1 | ×1 |  | `src/frontend/lib/perf/records.ts:28-30` |
| [`listenForRecords`](#interface-listenForRecords) | function | ×1 | ×1 | Call `listener` for every record added from now on, in place of a former listener. | `src/frontend/lib/perf/records.ts:24-26` |
| [`takeRecords`](#interface-takeRecords) | function | ×1 | ×1 | Empty the buffer, without the records too old for the backend. | `src/frontend/lib/perf/records.ts:50-55` |

<a id="interface-addPageRecord"></a>

**`addPageRecord`** · `src/frontend/lib/perf/records.ts:36-40` · function · ×2 files · ×2 uses

```ts
export function addPageRecord(record: RecordContent): void
```

Add a record of an event that ended now; its detail gets what is in front now, where it does not say so itself.
Leave out a value that may break the backend's patterns: it refuses the whole batch for one.

<a id="interface-bufferRecord"></a>

**`bufferRecord`** · `src/frontend/lib/perf/records.ts:43-47` · function · ×2 files · ×3 uses

```ts
export function bufferRecord(record: BufferedRecord): void
```

Add a record; a full buffer drops its oldest one.

<a id="interface-RecordContent"></a>

**`RecordContent`** · `src/frontend/lib/perf/records.ts:7` · type · ×1 files · ×2 uses

```ts
export type RecordContent
```

<a id="interface-hasRecords"></a>

**`hasRecords`** · `src/frontend/lib/perf/records.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function hasRecords(): boolean
```

<a id="interface-listenForRecords"></a>

**`listenForRecords`** · `src/frontend/lib/perf/records.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function listenForRecords(listener: () => void): void
```

Call `listener` for every record added from now on, in place of a former listener.

<a id="interface-takeRecords"></a>

**`takeRecords`** · `src/frontend/lib/perf/records.ts:50-55` · function · ×1 files · ×1 uses

```ts
export function takeRecords(): PageRecord[]
```

Empty the buffer, without the records too old for the backend.
