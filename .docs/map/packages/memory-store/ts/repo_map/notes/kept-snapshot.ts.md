# `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`

Keeps each repository's last read map in memory and reads it again only when something on disk changed.

Reading a whole map analyses every source file, too costly to repeat at each request of the map viewer. Before reusing a kept snapshot (one read of the whole map), this file compares the size, times and identity of everything the snapshot was read from.

Consumes:
- The whole read of a repository's map
- The git index, the ignore file, every file of the module tree, the note logs and the overview logs of the tree's directories, as named by their owners

Provides:
- The current snapshot with a fingerprint that stays equal while nothing it was read from changed
- Concurrent requests share one pending read; a failed read is not kept
- A kept snapshot can be dropped by repository name

Invariants:
- Whatever else the whole read comes to depend on must be added to the fingerprint, else the kept snapshot goes stale
- The fingerprint is taken before the read it covers, so a change during a read leads to another read

State:
- One pending or finished read per repository name, in the memory of the process

Facts:
- A write during a read that keeps the size and falls within the file system's timestamp granularity goes unseen
- A kept read is also dropped from use when the repository is asked for with another checkout directory

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/versions.ts`](versions.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](../pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createSnapshotKeeper`](#interface-createSnapshotKeeper) | function | ×1 | ×1 | A keeper of the last snapshot of each repository read from its store under `root` (default memory-store's). | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:58-82` |
| [`KeptSnapshot`](#interface-KeptSnapshot) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:35-39` |
| [`SnapshotKeeper`](#interface-SnapshotKeeper) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:45-50` |

<a id="interface-createSnapshotKeeper"></a>

**`createSnapshotKeeper`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:58-82` · function · ×1 files · ×1 uses

```ts
export function createSnapshotKeeper(root?: string): SnapshotKeeper
```

A keeper of the last snapshot of each repository read from its store under `root` (default memory-store's).

- The check at each request takes about 10 ms at 5,700 files
- Concurrent requests share one pending read; a failed read is not kept

<a id="interface-KeptSnapshot"></a>

**`KeptSnapshot`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:35-39` · interface · ×0 files · ×0 uses

```ts
export interface KeptSnapshot
```

<a id="interface-SnapshotKeeper"></a>

**`SnapshotKeeper`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:45-50` · interface · ×0 files · ×0 uses

```ts
export interface SnapshotKeeper
```
