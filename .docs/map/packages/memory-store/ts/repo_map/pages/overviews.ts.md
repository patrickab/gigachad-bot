# `packages/memory-store/ts/repo_map/pages/overviews.ts`

Stores every version of each directory's overview in an append-only log per directory, and picks the one that fits.

Overviews live outside the repository, beside the file notes, in one store that all worktrees share. A writer names the version it read, so two writers working from the same version in one checkout cannot silently overwrite each other.

Consumes:
- The append-only log of memory-store and the store directory resolved by the caller
- The staleness rule, which decides whether a version is current for a directory's fingerprint

Provides:
- Every version of the overviews of given directories, oldest first
- The choice of version for a directory's fingerprint: the newest one current for it, else the newest
- Appends of a new text or a confirmation, stored only when the named base is the version chosen for the writer's fingerprint, else answering the chosen one; without any version yet, a confirm or a named base fails with no_overview

Invariants:
- The base is compared under the directory log's own lock; the stored version becomes the chosen one for its fingerprint, so of concurrent writes from one tree on one base exactly one is stored
- The older shared log is read-only history: never appended to or rewritten
- The text is stored as rendered at the write, because the parent directory's staleness compares a digest of it

State:
- overviews/<directory>.jsonl under the store directory, with .root.jsonl for the root
- overviews.jsonl, the older log shared by all directories, still read where it exists

Facts:
- Writes from two trees on the same base are both stored when the base is still current for the second tree
- A directory's history is its versions in the older log, then those of its own log
- The two logs use different record names so that a new version id can never equal an old one
- A damaged log fails as store_malformed, on a read and on an append, and is left as it is
- A confirmation copies the text and parts of the chosen version into a new version
- `latestOverviews` ignores the tree; in this repository only tests call it

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](page.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Baseline`](#interface-Baseline) | interface | ×2 | ×5 | The state of a directory an overview was written against. | `packages/memory-store/ts/repo_map/pages/overviews.ts:12-17` |
| [`StoredOverview`](#interface-StoredOverview) | interface | ×2 | ×9 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:19-30` |
| [`overviewVersions`](#interface-overviewVersions) | function | ×2 | ×3 | Every version of each of `directories` that has one, oldest first; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:102-116` |
| [`AppendResult`](#interface-AppendResult) | type | ×1 | ×1 | `current`: the version chosen for the writer's baseline, which is not the base; nothing was stored. | `packages/memory-store/ts/repo_map/pages/overviews.ts:48` |
| [`VersionAppend`](#interface-VersionAppend) | interface | ×1 | ×1 | A version to append, without what it says. | `packages/memory-store/ts/repo_map/pages/overviews.ts:33-39` |
| [`appendConfirm`](#interface-appendConfirm) | function | ×1 | ×1 | Append a version that says what its base says; throws `no_overview` in a directory without any version. | `packages/memory-store/ts/repo_map/pages/overviews.ts:148-155` |
| [`appendOverview`](#interface-appendOverview) | function | ×1 | ×1 | Append a version with a new text; throws `no_overview` for a base in a directory without any version. | `packages/memory-store/ts/repo_map/pages/overviews.ts:138-145` |
| [`versionForBaseline`](#interface-versionForBaseline) | function | ×1 | ×1 | Of a directory's `versions` (oldest first) the newest that is current for `baseline`, else the newest. | `packages/memory-store/ts/repo_map/pages/overviews.ts:119-122` |
| [`OverviewAppend`](#interface-OverviewAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:41-45` |
| [`latestOverviews`](#interface-latestOverviews) | function | ×0 | ×0 | The latest version of each of `directories` that has one, whatever tree it was written for. | `packages/memory-store/ts/repo_map/pages/overviews.ts:125-131` |

<a id="interface-Baseline"></a>

**`Baseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:12-17` · interface · ×2 files · ×5 uses

```ts
export interface Baseline
```

The state of a directory an overview was written against.

<a id="interface-StoredOverview"></a>

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:19-30` · interface · ×2 files · ×9 uses

```ts
export interface StoredOverview
```

<a id="interface-overviewVersions"></a>

**`overviewVersions`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:102-116` · function · ×2 files · ×3 uses

```ts
export async function overviewVersions(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview[]>>
```

Every version of each of `directories` that has one, oldest first; creates nothing.

<a id="interface-AppendResult"></a>

**`AppendResult`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:48` · type · ×1 files · ×1 uses

```ts
export type AppendResult
```

`current`: the version chosen for the writer's baseline, which is not the base; nothing was stored.

<a id="interface-VersionAppend"></a>

**`VersionAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:33-39` · interface · ×1 files · ×1 uses

```ts
export interface VersionAppend
```

A version to append, without what it says.

<a id="interface-appendConfirm"></a>

**`appendConfirm`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:148-155` · function · ×1 files · ×1 uses

```ts
export function appendConfirm(store: ResolvedStore, next: VersionAppend): Promise<AppendResult>
```

Append a version that says what its base says; throws `no_overview` in a directory without any version.

<a id="interface-appendOverview"></a>

**`appendOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:138-145` · function · ×1 files · ×1 uses

```ts
export function appendOverview(store: ResolvedStore, { text, parts, ...next }: OverviewAppend): Promise<AppendResult>
```

Append a version with a new text; throws `no_overview` for a base in a directory without any version.

<a id="interface-versionForBaseline"></a>

**`versionForBaseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:119-122` · function · ×1 files · ×1 uses

```ts
export function versionForBaseline(versions: readonly StoredOverview[], baseline: Baseline): StoredOverview | undefined
```

Of a directory's `versions` (oldest first) the newest that is current for `baseline`, else the newest.

<a id="interface-OverviewAppend"></a>

**`OverviewAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:41-45` · interface · ×0 files · ×0 uses

```ts
export interface OverviewAppend extends VersionAppend
```

<a id="interface-latestOverviews"></a>

**`latestOverviews`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:125-131` · function · ×0 files · ×0 uses

```ts
export async function latestOverviews(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview>>
```

The latest version of each of `directories` that has one, whatever tree it was written for.
