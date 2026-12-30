# `packages/memory-store/ts/repo_map/folder-ids.ts`

Short IDs for directories: the start of the sha256 of a directory's path, one length for all directories of a tree. IDs…

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoriesWithId`](#interface-directoriesWithId) | function | ×2 | ×2 | Every one of `directories` whose sha256 starts with `id`. | `packages/memory-store/ts/repo_map/folder-ids.ts:19-21` |
| [`folderIdsOf`](#interface-folderIdsOf) | function | ×2 | ×1 | Each directory with its ID, at the shortest length at which all IDs are unique. | `packages/memory-store/ts/repo_map/folder-ids.ts:11-16` |

<a id="interface-directoriesWithId"></a>

**`directoriesWithId`** · `packages/memory-store/ts/repo_map/folder-ids.ts:19-21` · function · ×2 files · ×2 uses

```ts
export function directoriesWithId(directories: Iterable<DirectoryPath>, id: string): DirectoryPath[]
```

Every one of `directories` whose sha256 starts with `id`.

<a id="interface-folderIdsOf"></a>

**`folderIdsOf`** · `packages/memory-store/ts/repo_map/folder-ids.ts:11-16` · function · ×2 files · ×1 uses

```ts
export function folderIdsOf(directories: Iterable<DirectoryPath>): Map<DirectoryPath, string>
```

Each directory with its ID, at the shortest length at which all IDs are unique.
