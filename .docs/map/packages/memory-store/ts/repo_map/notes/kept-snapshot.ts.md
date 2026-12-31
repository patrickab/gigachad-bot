# `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`

Keeps each repository's last read map in memory and reads it again only when something on disk changed.

Reading a whole map analyses every source file, too costly to repeat at each request of the map viewer. Before reusing a kept snapshot (one read of the whole map), this file compares the size, times and identity of everything the snapshot was read from.

Consumes:
- The whole read of a repository's map
- The record of every file and directory the whole read opened (`file-reads.ts`)

Provides:
- The current snapshot with a fingerprint that stays equal while nothing it was read from changed
- Concurrent requests share one pending read; a failed read is not kept
- A kept snapshot can be dropped by repository name

Invariants:
- Whatever else the whole read comes to depend on must be recorded with `recordFileRead`, else the kept snapshot goes stale
- Each file is stamped right before it is read, so a change during a read leads to another read

State:
- One pending or finished read per repository name, in the memory of the process

Facts:
- A snapshot is not reused when one of its files changed within 20 ms before the read began or during it; a file system with coarser times, such as whole seconds, is not covered
- A kept read is also dropped from use when the repository is asked for with another checkout directory
- A test that counts reads must wait about 40 ms after writing files, because a snapshot of just-written files is read again

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/file-reads.ts`](../file-reads.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createSnapshotKeeper`](#interface-createSnapshotKeeper) | function | ×1 | ×1 | A keeper of the snapshots of repositories whose stores lie under `root` (default memory-store's). | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:26-50` |
| [`KeptSnapshot`](#interface-KeptSnapshot) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:7-11` |
| [`SnapshotKeeper`](#interface-SnapshotKeeper) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:18-23` |

<a id="interface-createSnapshotKeeper"></a>

**`createSnapshotKeeper`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:26-50` · function · ×1 files · ×1 uses

```ts
export function createSnapshotKeeper(root?: string): SnapshotKeeper
```

A keeper of the snapshots of repositories whose stores lie under `root` (default memory-store's).

<a id="interface-KeptSnapshot"></a>

**`KeptSnapshot`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:7-11` · interface · ×0 files · ×0 uses

```ts
export interface KeptSnapshot
```

<a id="interface-SnapshotKeeper"></a>

**`SnapshotKeeper`** · `packages/memory-store/ts/repo_map/notes/kept-snapshot.ts:18-23` · interface · ×0 files · ×0 uses

```ts
export interface SnapshotKeeper
```
