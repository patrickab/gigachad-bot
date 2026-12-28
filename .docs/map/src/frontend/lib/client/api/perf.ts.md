# `src/frontend/lib/client/api/perf.ts`

The call that stores what the page measured about itself.

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PageRecord`](#interface-PageRecord) | interface | ×2 | ×4 | One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is… | `src/frontend/lib/client/api/perf.ts:8-18` |
| [`sendPageRecords`](#interface-sendPageRecords) | function | ×1 | ×1 | Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive`… | `src/frontend/lib/client/api/perf.ts:21-23` |
| [`PageRecordArea`](#interface-PageRecordArea) | type | ×0 | ×0 |  | `src/frontend/lib/client/api/perf.ts:4-5` |

<a id="interface-PageRecord"></a>

**`PageRecord`** · `src/frontend/lib/client/api/perf.ts:8-18` · interface · ×2 files · ×4 uses

```ts
export interface PageRecord
```

One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is left out.

<a id="interface-sendPageRecords"></a>

**`sendPageRecords`** · `src/frontend/lib/client/api/perf.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void>
```

Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB.

<a id="interface-PageRecordArea"></a>

**`PageRecordArea`** · `src/frontend/lib/client/api/perf.ts:4-5` · type · ×0 files · ×0 uses

```ts
export type PageRecordArea
```
