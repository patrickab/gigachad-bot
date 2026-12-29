# `packages/memory-store/ts/repo_map/pages/overviews.ts`

Stores every version of each directory's overview in an append-only log per directory, and picks the closest one.

Overviews live outside the repository, beside the file notes, in one store that all worktrees share. A writer names the version it read, so two writers working on the same directory content cannot silently overwrite each other.

Consumes:
- The append-only log of memory-store and the store directory resolved by the caller
- The staleness rule, whose reasons count how far a version is from a directory's fingerprint

Provides:
- Every version of the overviews of given directories, oldest first
- The choice of version for a directory's fingerprint: the one with the fewest stale reasons, the newest of those on a tie
- Appends of new parts with their rendered text, or of a confirmation of the named base, refused with the chosen version when another version than the base is current for the writer's fingerprint, or the base (none included) names no version of a directory that has some
- A confirm or a named base in a directory without any version fails with no_overview

Invariants:
- The base is judged under the directory log's own lock; the stored version becomes the chosen one for its fingerprint, so of concurrent writes on one base for the same fingerprint exactly one is stored
- The text is stored as rendered at the write, because the parent directory's staleness compares a digest of it

State:
- overviews/<directory>.jsonl under the store directory, with .root.jsonl for the root

Facts:
- A write is stored although newer versions for other trees exist, as long as none of them fits the writer's tree
- A confirmation copies the text and parts of the base, which need not be the version the writer's tree shows
- A damaged log fails as store_malformed, on a read and on an append, and is left as it is

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](page.ts.md)
- [`packages/memory-store/ts/repo_map/pages/staleness.ts`](staleness.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Baseline`](#interface-Baseline) | interface | ×2 | ×5 | The state of a directory an overview was written against. | `packages/memory-store/ts/repo_map/pages/overviews.ts:13-18` |
| [`StoredOverview`](#interface-StoredOverview) | interface | ×2 | ×8 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:20-30` |
| [`overviewVersions`](#interface-overviewVersions) | function | ×2 | ×3 | Every version of each of `directories` that has one, oldest first; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:82-93` |
| [`AppendResult`](#interface-AppendResult) | type | ×1 | ×1 | `current`: the version chosen for the writer's baseline; nothing was stored. | `packages/memory-store/ts/repo_map/pages/overviews.ts:48` |
| [`VersionAppend`](#interface-VersionAppend) | interface | ×1 | ×1 | A version to append, without what it says. | `packages/memory-store/ts/repo_map/pages/overviews.ts:33-39` |
| [`appendConfirm`](#interface-appendConfirm) | function | ×1 | ×1 | Append a version that says what its base says; throws `no_overview` in a directory without any version. | `packages/memory-store/ts/repo_map/pages/overviews.ts:132-139` |
| [`appendOverview`](#interface-appendOverview) | function | ×1 | ×1 | Append a version with new parts; throws `no_overview` for a base in a directory without any version. | `packages/memory-store/ts/repo_map/pages/overviews.ts:122-129` |
| [`versionForBaseline`](#interface-versionForBaseline) | function | ×1 | ×1 | The version of a directory's `versions` (oldest first) that a tree with `baseline` shows. | `packages/memory-store/ts/repo_map/pages/overviews.ts:113-115` |
| [`OverviewAppend`](#interface-OverviewAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:41-45` |

<a id="interface-Baseline"></a>

**`Baseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:13-18` · interface · ×2 files · ×5 uses

```ts
export interface Baseline
```

The state of a directory an overview was written against.

<a id="interface-StoredOverview"></a>

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:20-30` · interface · ×2 files · ×8 uses

```ts
export interface StoredOverview
```

<a id="interface-overviewVersions"></a>

**`overviewVersions`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:82-93` · function · ×2 files · ×3 uses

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

`current`: the version chosen for the writer's baseline; nothing was stored.

<a id="interface-VersionAppend"></a>

**`VersionAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:33-39` · interface · ×1 files · ×1 uses

```ts
export interface VersionAppend
```

A version to append, without what it says.

<a id="interface-appendConfirm"></a>

**`appendConfirm`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:132-139` · function · ×1 files · ×1 uses

```ts
export function appendConfirm(store: ResolvedStore, next: VersionAppend): Promise<AppendResult>
```

Append a version that says what its base says; throws `no_overview` in a directory without any version.

<a id="interface-appendOverview"></a>

**`appendOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:122-129` · function · ×1 files · ×1 uses

```ts
export function appendOverview(store: ResolvedStore, { text, parts, ...next }: OverviewAppend): Promise<AppendResult>
```

Append a version with new parts; throws `no_overview` for a base in a directory without any version.

<a id="interface-versionForBaseline"></a>

**`versionForBaseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:113-115` · function · ×1 files · ×1 uses

```ts
export function versionForBaseline(versions: readonly StoredOverview[], baseline: Baseline): StoredOverview | undefined
```

The version of a directory's `versions` (oldest first) that a tree with `baseline` shows.

<a id="interface-OverviewAppend"></a>

**`OverviewAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:41-45` · interface · ×0 files · ×0 uses

```ts
export interface OverviewAppend extends VersionAppend
```
