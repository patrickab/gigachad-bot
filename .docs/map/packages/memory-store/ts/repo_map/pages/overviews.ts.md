# `packages/memory-store/ts/repo_map/pages/overviews.ts`

Stored versions of directory overviews: one add-only log per directory, with compare-and-append against a base version.

An append succeeds only when its base is the directory's latest version under the log's lock; otherwise it answers the latest and writes nothing. Still reads a single-file legacy log overviews.jsonl written by the factory, read-only history.

Consumes:
- memory-store Log, record, field constructors, through ts/plugin-kit.ts
- repo_map/store.ts readStoreLog, prepareStoreForAppend

Provides:
- latestOverviews, appendOverview, Baseline, StoredOverview, OverviewAppend, AppendResult

Invariants:
- The legacy log is never appended to or rewritten
- A damaged log fails the read as store_malformed

Facts:
- Legacy overviews.jsonl exists on this machine only in ~/.pi/memory_store/repo-map (6 lines), a store that also holds overviews/
- Same Log-wrapper/append shape as notes/versions.ts

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](page.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Baseline`](#interface-Baseline) | interface | ×2 | ×5 | What an overview was written against: each part of its directory with a digest of that part's description. | `packages/memory-store/ts/repo_map/pages/overviews.ts:26-31` |
| [`latestOverviews`](#interface-latestOverviews) | function | ×2 | ×3 | The latest version of each of `directories` that has one; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` |
| [`StoredOverview`](#interface-StoredOverview) | interface | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:33-45` |
| [`appendOverview`](#interface-appendOverview) | function | ×1 | ×1 | Appends a version to the directory's own log when `base` is its latest version (legacy included), else answers that… | `packages/memory-store/ts/repo_map/pages/overviews.ts:162-185` |
| [`AppendResult`](#interface-AppendResult) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:59` |
| [`OverviewAppend`](#interface-OverviewAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:47-57` |

<a id="interface-Baseline"></a>

**`Baseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:26-31` · interface · ×2 files · ×5 uses

```ts
export interface Baseline
```

What an overview was written against: each part of its directory with a digest of that part's description.

<a id="interface-latestOverviews"></a>

**`latestOverviews`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` · function · ×2 files · ×3 uses

```ts
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>>
```

The latest version of each of `directories` that has one; creates nothing.

<a id="interface-StoredOverview"></a>

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:33-45` · interface · ×1 files · ×4 uses

```ts
export interface StoredOverview
```

<a id="interface-appendOverview"></a>

**`appendOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:162-185` · function · ×1 files · ×1 uses

```ts
export async function appendOverview(store: ResolvedStore, next: OverviewAppend): Promise<AppendResult>
```

Appends a version to the directory's own log when `base` is its latest version (legacy included), else answers that latest version and writes nothing.

<a id="interface-AppendResult"></a>

**`AppendResult`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:59` · type · ×0 files · ×0 uses

```ts
export type AppendResult
```

<a id="interface-OverviewAppend"></a>

**`OverviewAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:47-57` · interface · ×0 files · ×0 uses

```ts
export interface OverviewAppend
```
