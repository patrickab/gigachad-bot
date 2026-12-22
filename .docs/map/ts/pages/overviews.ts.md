# `ts/pages/overviews.ts`

Stores and reads the versions of directory overviews in one add-only log per directory.

Each directory's log is `overviews/<directory>.jsonl`, the root's `overviews/.root.jsonl`. A legacy `overviews.jsonl` of the pinned factory is read as history only.

Consumes:
- memory-store Log and field kinds
- readStoreLog, prepareStoreForAppend (ts/store.ts)

Provides:
- latestOverviews, appendOverview
- Baseline, StoredOverview, OverviewAppend, AppendResult types

Invariants:
- A directory's latest is its own log's last, else its last legacy version; legacy is never appended to or rewritten
- An append compares `base` with the latest under the log's own lock, so of concurrent appends on one base exactly one is stored
- An append reads the directory's own log through readStoreLog before appendWith, so a damaged log fails with store_malformed and nothing is written (appendWith reads strictly before its callback)
- A version stores `text` always and `parts` as JSON or null; text is never re-rendered at read
- Legacy ids (`overview-<n>`) never equal new ones (`directory-overview-<n>`)
- A read opens only the logs asked for plus the legacy log once

State:
- `<store>/overviews/<directory>.jsonl`, `<store>/overviews.jsonl` (legacy, read only)

## Directory

- [`ts/pages/`](../pages.md)

## Imports

- [`ts/store.ts`](../store.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`ts/pages/page.ts`](page.ts.md)
- [`ts/pages/staleness.ts`](staleness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Baseline`](#interface-Baseline) | interface | ×2 | ×5 | What an overview was written against: each part of its directory with a digest of that part's description. | `ts/pages/overviews.ts:26-31` |
| [`latestOverviews`](#interface-latestOverviews) | function | ×2 | ×3 | The latest version of each of `directories` that has one; creates nothing. | `ts/pages/overviews.ts:132-144` |
| [`StoredOverview`](#interface-StoredOverview) | interface | ×1 | ×4 |  | `ts/pages/overviews.ts:33-45` |
| [`appendOverview`](#interface-appendOverview) | function | ×1 | ×1 | Appends a version to the directory's own log when `base` is its latest version (legacy included), else answers that… | `ts/pages/overviews.ts:162-185` |
| [`AppendResult`](#interface-AppendResult) | type | ×0 | ×0 |  | `ts/pages/overviews.ts:59` |
| [`OverviewAppend`](#interface-OverviewAppend) | interface | ×0 | ×0 |  | `ts/pages/overviews.ts:47-57` |

<a id="interface-Baseline"></a>

**`Baseline`** · `ts/pages/overviews.ts:26-31` · interface · ×2 files · ×5 uses

```ts
export interface Baseline
```

What an overview was written against: each part of its directory with a digest of that part's description.

<a id="interface-latestOverviews"></a>

**`latestOverviews`** · `ts/pages/overviews.ts:132-144` · function · ×2 files · ×3 uses

```ts
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>>
```

The latest version of each of `directories` that has one; creates nothing.

<a id="interface-StoredOverview"></a>

**`StoredOverview`** · `ts/pages/overviews.ts:33-45` · interface · ×1 files · ×4 uses

```ts
export interface StoredOverview
```

<a id="interface-appendOverview"></a>

**`appendOverview`** · `ts/pages/overviews.ts:162-185` · function · ×1 files · ×1 uses

```ts
export async function appendOverview(store: ResolvedStore, next: OverviewAppend): Promise<AppendResult>
```

Appends a version to the directory's own log when `base` is its latest version (legacy included), else answers that latest version and writes nothing.

<a id="interface-AppendResult"></a>

**`AppendResult`** · `ts/pages/overviews.ts:59` · type · ×0 files · ×0 uses

```ts
export type AppendResult
```

<a id="interface-OverviewAppend"></a>

**`OverviewAppend`** · `ts/pages/overviews.ts:47-57` · interface · ×0 files · ×0 uses

```ts
export interface OverviewAppend
```
