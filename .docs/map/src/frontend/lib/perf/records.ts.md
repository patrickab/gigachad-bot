# `src/frontend/lib/perf/records.ts`

The bounded buffer of the page's performance records (contract browser-records).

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
| [`addPageRecord`](#interface-addPageRecord) | function | ×2 | ×2 | Add a record of an event that ended now; its detail gets what is in front now, where it does not say so itself. | `src/frontend/lib/perf/records.ts:35-39` |
| [`bufferRecord`](#interface-bufferRecord) | function | ×2 | ×3 | Add a record that is built when it leaves. A full buffer drops its oldest one. | `src/frontend/lib/perf/records.ts:42-46` |
| [`RecordContent`](#interface-RecordContent) | type | ×1 | ×2 |  | `src/frontend/lib/perf/records.ts:10` |
| [`hasRecords`](#interface-hasRecords) | function | ×1 | ×1 |  | `src/frontend/lib/perf/records.ts:30-32` |
| [`listenForRecords`](#interface-listenForRecords) | function | ×1 | ×1 | Call `listener` for every record added from now on. | `src/frontend/lib/perf/records.ts:26-28` |
| [`takeRecords`](#interface-takeRecords) | function | ×1 | ×1 | Empty the buffer into records as they are sent now. | `src/frontend/lib/perf/records.ts:49-54` |

<a id="interface-addPageRecord"></a>

**`addPageRecord`** · `src/frontend/lib/perf/records.ts:35-39` · function · ×2 files · ×2 uses

```ts
export function addPageRecord(record: RecordContent): void
```

Add a record of an event that ended now; its detail gets what is in front now, where it does not say so itself.

<a id="interface-bufferRecord"></a>

**`bufferRecord`** · `src/frontend/lib/perf/records.ts:42-46` · function · ×2 files · ×3 uses

```ts
export function bufferRecord(record: BufferedRecord): void
```

Add a record that is built when it leaves. A full buffer drops its oldest one.

<a id="interface-RecordContent"></a>

**`RecordContent`** · `src/frontend/lib/perf/records.ts:10` · type · ×1 files · ×2 uses

```ts
export type RecordContent
```

<a id="interface-hasRecords"></a>

**`hasRecords`** · `src/frontend/lib/perf/records.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function hasRecords(): boolean
```

<a id="interface-listenForRecords"></a>

**`listenForRecords`** · `src/frontend/lib/perf/records.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function listenForRecords(listener: () => void): void
```

Call `listener` for every record added from now on.

<a id="interface-takeRecords"></a>

**`takeRecords`** · `src/frontend/lib/perf/records.ts:49-54` · function · ×1 files · ×1 uses

```ts
export function takeRecords(): PageRecord[]
```

Empty the buffer into records as they are sent now.
