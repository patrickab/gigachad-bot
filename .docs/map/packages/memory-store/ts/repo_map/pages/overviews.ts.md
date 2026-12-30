# `packages/memory-store/ts/repo_map/pages/overviews.ts`

Stores every version of each directory's overview in an append-only log per directory, and picks the closest one.

Overviews live outside the repository, beside the file notes, in one store that all worktrees share. A writer names the version it read, so two writers working on the same directory content cannot silently overwrite each other. A renamed directory that has no overview of its own shows the versions stored under its earlier path.

Consumes:
- The append-only log of memory-store and the store directory resolved by the caller
- The staleness rule, whose reasons count how far a version is from a directory's fingerprint
- The directory renames of git's history, for carried overviews

Provides:
- Every version of the overviews of given directories, oldest first
- For the directories of a tree, the same with a renamed directory's versions carried over: marked with the earlier path, their where-to-change and baseline paths rewritten to the new one
- The choice of version for a directory's fingerprint: the one with the fewest stale reasons, the newest of those on a tie
- Appends of new parts with their rendered text, or of a confirmation of the named base, refused with the chosen version when another version than the base is current for the writer's fingerprint, or the base (none included) names no version of a directory that has some
- A confirm or a named base in a directory without any version, own or carried, fails with no_overview

Invariants:
- The base is judged under the directory log's own lock; the stored version becomes the chosen one for its fingerprint, so of concurrent writes on one base for the same fingerprint exactly one is stored
- The text is stored as rendered at the write, because the parent directory's staleness compares a digest of it
- Carried versions count for an append only while the directory's own log is empty; the log under the earlier path is not written

State:
- overviews/<directory>.jsonl under the store directory, with .root.jsonl for the root

Facts:
- A write is stored although newer versions for other trees exist, as long as none of them fits the writer's tree
- A confirmation copies the text and parts of the base, which need not be the version the writer's tree shows
- The stored text of a carried version, and of its confirmations, still names the earlier paths
- Only a directory with no version of its own is carried, and only from an earlier path that has a log and is no directory of the tree
- Git's whole history is read only when some directory lacks a version and the store holds a log of a directory outside the tree
- Before that history read HEAD's reflog is recorded as read, so a kept snapshot with carried overviews notices a moved HEAD
- A damaged log fails as store_malformed, on a read and on an append, and is left as it is

## Directory

- [`packages/memory-store/ts/repo_map/pages/`](../pages.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/folder-moves.ts`](../folder-moves.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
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
| [`Baseline`](#interface-Baseline) | interface | ×2 | ×5 | The state of a directory an overview was written against. | `packages/memory-store/ts/repo_map/pages/overviews.ts:16-21` |
| [`StoredOverview`](#interface-StoredOverview) | interface | ×2 | ×7 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:23-35` |
| [`overviewVersionsInTree`](#interface-overviewVersionsInTree) | function | ×2 | ×3 | `overviewVersions` for `directories` of `tree`, the tree of `commit`; one without any version has those of the… | `packages/memory-store/ts/repo_map/pages/overviews.ts:105-128` |
| [`AppendResult`](#interface-AppendResult) | type | ×1 | ×1 | `current`: the version chosen for the writer's baseline; nothing was stored. | `packages/memory-store/ts/repo_map/pages/overviews.ts:55` |
| [`VersionAppend`](#interface-VersionAppend) | interface | ×1 | ×1 | A version to append, without what it says. | `packages/memory-store/ts/repo_map/pages/overviews.ts:38-46` |
| [`appendConfirm`](#interface-appendConfirm) | function | ×1 | ×1 | Append a version that says what its base says; throws `no_overview` in a directory without any version. | `packages/memory-store/ts/repo_map/pages/overviews.ts:192-199` |
| [`appendOverview`](#interface-appendOverview) | function | ×1 | ×1 | Append a version with new parts; throws `no_overview` for a base in a directory without any version. | `packages/memory-store/ts/repo_map/pages/overviews.ts:182-189` |
| [`versionForBaseline`](#interface-versionForBaseline) | function | ×1 | ×1 | The version of a directory's `versions` (oldest first) that a tree with `baseline` shows. | `packages/memory-store/ts/repo_map/pages/overviews.ts:173-175` |
| [`OverviewAppend`](#interface-OverviewAppend) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/pages/overviews.ts:48-52` |
| [`overviewVersions`](#interface-overviewVersions) | function | ×0 | ×0 | Every version of each of `directories` that has one, oldest first; creates nothing. | `packages/memory-store/ts/repo_map/pages/overviews.ts:88-99` |

<a id="interface-Baseline"></a>

**`Baseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:16-21` · interface · ×2 files · ×5 uses

```ts
export interface Baseline
```

The state of a directory an overview was written against.

<a id="interface-StoredOverview"></a>

**`StoredOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:23-35` · interface · ×2 files · ×7 uses

```ts
export interface StoredOverview
```

<a id="interface-overviewVersionsInTree"></a>

**`overviewVersionsInTree`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:105-128` · function · ×2 files · ×3 uses

```ts
export async function overviewVersionsInTree(
  repositoryDir: string,
  store: ResolvedStore,
  tree: ModuleTree,
  directories: readonly DirectoryPath[],
  commit = "HEAD",
): Promise<Map<DirectoryPath, StoredOverview[]>>
```

`overviewVersions` for `directories` of `tree`, the tree of `commit`; one without any version has those of the directory
it was renamed from, their paths read under the new one.

<a id="interface-AppendResult"></a>

**`AppendResult`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:55` · type · ×1 files · ×1 uses

```ts
export type AppendResult
```

`current`: the version chosen for the writer's baseline; nothing was stored.

<a id="interface-VersionAppend"></a>

**`VersionAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:38-46` · interface · ×1 files · ×1 uses

```ts
export interface VersionAppend
```

A version to append, without what it says.

<a id="interface-appendConfirm"></a>

**`appendConfirm`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:192-199` · function · ×1 files · ×1 uses

```ts
export function appendConfirm(store: ResolvedStore, next: VersionAppend): Promise<AppendResult>
```

Append a version that says what its base says; throws `no_overview` in a directory without any version.

<a id="interface-appendOverview"></a>

**`appendOverview`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:182-189` · function · ×1 files · ×1 uses

```ts
export function appendOverview(store: ResolvedStore, { text, parts, ...next }: OverviewAppend): Promise<AppendResult>
```

Append a version with new parts; throws `no_overview` for a base in a directory without any version.

<a id="interface-versionForBaseline"></a>

**`versionForBaseline`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:173-175` · function · ×1 files · ×1 uses

```ts
export function versionForBaseline(versions: readonly StoredOverview[], baseline: Baseline): StoredOverview | undefined
```

The version of a directory's `versions` (oldest first) that a tree with `baseline` shows.

<a id="interface-OverviewAppend"></a>

**`OverviewAppend`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:48-52` · interface · ×0 files · ×0 uses

```ts
export interface OverviewAppend extends VersionAppend
```

<a id="interface-overviewVersions"></a>

**`overviewVersions`** · `packages/memory-store/ts/repo_map/pages/overviews.ts:88-99` · function · ×0 files · ×0 uses

```ts
export async function overviewVersions(
  store: ResolvedStore,
  directories: readonly DirectoryPath[],
): Promise<Map<DirectoryPath, StoredOverview[]>>
```

Every version of each of `directories` that has one, oldest first; creates nothing.
