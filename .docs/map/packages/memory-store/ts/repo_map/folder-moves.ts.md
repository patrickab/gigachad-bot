# `packages/memory-store/ts/repo_map/folder-moves.ts`

Answers from git's history where the files of directories that no longer exist lie now, and which directory a present…

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](pages/overviews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`directoriesHolding`](#interface-directoriesHolding) | function | ×1 | ×1 | The root and every other directory `path` lies in. | `packages/memory-store/ts/repo_map/folder-moves.ts:11-13` |
| [`readFolderMoves`](#interface-readFolderMoves) | function | ×1 | ×2 | Where the files of each directory that is gone from the tree of `commit` lie now, from the renames git finds in its… | `packages/memory-store/ts/repo_map/folder-moves.ts:21-48` |
| [`readFormerDirectories`](#interface-readFormerDirectories) | function | ×1 | ×1 | The directories each directory of the tree of `commit` was before, newest first: each was renamed to the one before it… | `packages/memory-store/ts/repo_map/folder-moves.ts:57-68` |

<a id="interface-directoriesHolding"></a>

**`directoriesHolding`** · `packages/memory-store/ts/repo_map/folder-moves.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function directoriesHolding(path: string): DirectoryPath[]
```

The root and every other directory `path` lies in.

<a id="interface-readFolderMoves"></a>

**`readFolderMoves`** · `packages/memory-store/ts/repo_map/folder-moves.ts:21-48` · function · ×1 files · ×2 uses

```ts
export async function readFolderMoves(repositoryDir: string, commit: string): Promise<ReadonlyMap<DirectoryPath, DirectoryPath[]>>
```

Where the files of each directory that is gone from the tree of `commit` lie now, from the renames git finds in its history.

- Counts every file the directory ever held; without a rename that leads into the tree the value is `[]`
- A file that kept its place below the moved directory names that directory: `old/sub/a.ts` -> `new/sub/a.ts` counts as `new`

<a id="interface-readFormerDirectories"></a>

**`readFormerDirectories`** · `packages/memory-store/ts/repo_map/folder-moves.ts:57-68` · function · ×1 files · ×1 uses

```ts
export async function readFormerDirectories(repositoryDir: string, commit: string): Promise<ReadonlyMap<DirectoryPath, DirectoryPath[]>>
```

The directories each directory of the tree of `commit` was before, newest first: each was renamed to the one before it in the list.

- A gone directory was renamed to the one directory the commit it vanished in moved its files to; files that left earlier do not count
- Without an entry: a directory never renamed, or one that several directories were renamed to
- Reads the history of a commit once per process
