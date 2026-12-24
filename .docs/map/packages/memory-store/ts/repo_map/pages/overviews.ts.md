# `packages/memory-store/ts/repo_map/pages/overviews.ts`

Stores every version of each directory's overview in an append-only log per directory, and reads the latest.

Overviews live outside the repository, beside the file notes. A writer names the version it read, so two writers working from the same version cannot silently overwrite each other.

Consumes:
- The append-only log of memory-store and the store directory resolved by the caller

Provides:
- The latest overview of given directories
- An append that stores only when the named base is still the latest version, and otherwise answers the newer one; without any version yet, a confirm or a named base fails with no_overview

Invariants:
- The base is compared under the directory log's own lock, so of concurrent writes on one base exactly one is stored
- The older shared log is read-only history: never appended to or rewritten
- The text is stored as rendered at the write, because the parent directory's staleness compares a digest of it

State:
- overviews/<directory>.jsonl under the store directory, with .root.jsonl for the root
- overviews.jsonl, the older log shared by all directories, still read where it exists

Facts:
- A directory's own log wins over the older log; the older one counts only while the directory has no log of its own
- The two logs use different record names so that a new version id can never equal an old one
- The log is read before the append so that a damaged log fails as store_malformed instead of memory-store's own error
- A confirmation copies the latest text and parts into a new version, unlike a note confirmation, which stores no text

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
| [`StoredOverview`](#interface-StoredOverview) | interface | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:33-45` |
| [`latestOverviews`](#interface-latestOverviews) | function | ×2 | ×4 | The latest version of each of `directories` that has one; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` |
| [`appendOverview`](#interface-appendOverview) | function | ×1 | ×1 | Appends a version to the directory's own log when `base` is its latest version (legacy included), else answers that… | `packages/memory-store/ts/repo_map/pages/overviews.ts:162-185` |
| [`AppendResult`](#interface-AppendResult) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:59` |
| [`OverviewAppend`](#interface-OverviewAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:47-57` |

<a id="interface-Baseline"></a>

**`Baseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:26-31` · interface · ×2 files · ×5 uses

```ts
export interface Baseline
```

What an overview was written against: each part of its directory with a digest of that part's description.

<a id="interface-StoredOverview"></a>

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:33-45` · interface · ×2 files · ×5 uses

```ts
export interface StoredOverview
```

<a id="interface-latestOverviews"></a>

**`latestOverviews`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:132-144` · function · ×2 files · ×4 uses

```ts
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>>
```

The latest version of each of `directories` that has one; creates nothing.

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
