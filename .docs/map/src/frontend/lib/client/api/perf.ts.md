# `src/frontend/lib/client/api/perf.ts`

The route that stores what the page measured about itself (contract browser-records); `lib/perf` fills and sends the…

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PageRecord`](#interface-PageRecord) | interface | ×2 | ×4 |  | `src/frontend/lib/client/api/perf.ts:9-19` |
| [`sendPageRecords`](#interface-sendPageRecords) | function | ×1 | ×1 | Store 1 to 200 `records`; `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB. | `src/frontend/lib/client/api/perf.ts:22-24` |
| [`PageRecordArea`](#interface-PageRecordArea) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/perf.ts:6-7` |

<a id="interface-PageRecord"></a>

**`PageRecord`** · `src/frontend/lib/client/api/perf.ts:9-19` · interface · ×2 files · ×4 uses

```ts
export interface PageRecord
```

<a id="interface-sendPageRecords"></a>

**`sendPageRecords`** · `src/frontend/lib/client/api/perf.ts:22-24` · function · ×1 files · ×1 uses

```ts
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void>
```

Store 1 to 200 `records`; `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB.

<a id="interface-PageRecordArea"></a>

**`PageRecordArea`** · `src/frontend/lib/client/api/perf.ts:6-7` · type · ×0 files · ×0 uses

```ts
export type PageRecordArea
```
