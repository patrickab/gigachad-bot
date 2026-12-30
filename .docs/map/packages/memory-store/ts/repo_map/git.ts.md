# `packages/memory-store/ts/repo_map/git.ts`

All git access of the repository map: lists files, reads them at a commit and finds what changed, moved or vanished.

Keeps the map's git calls in one place, so the rest of the map works with paths and contents and does not start git itself. It serves reads of the working tree, of an earlier commit and of the history.

Consumes:
- The `git` program on the PATH, started through Bun

Provides:
- Tracked files of the index or of a commit, without submodules
- File contents at a commit, for many paths in one call
- The paths that differ between a commit and the working tree, with the untracked files git does not ignore
- The paths each commit of HEAD's history changed, without merges and in no promised order
- What each commit of a commit's first-parent history deleted or renamed, newest first, from which renamed directories are worked out
- The full hash of a commit named by a ref or abbreviation
- The name of a repository's store: the directory name of its primary checkout, the same from every linked worktree

Invariants:
- No helper changes the repository's index, working tree or refs
- A git call that exits non-zero throws `GitCommandError` with the command, directory, exit code and git's own message; resolving a store relies on this class to tell a failed git call from a bug
- The number of git processes does not grow with the number of paths

State:
- Matching ignore patterns at a commit uses a temporary index in the system's temporary directory, removed afterwards

Facts:
- Symlinks have no content when read at a commit: git stores the link text, which a read from disk never gives
- Paths containing a newline are skipped when reading at a commit, because they break git's line-based batch protocol
- The index's file list covers the directory it is given, with paths relative to it, while a commit's file list covers the whole tree relative to the repository root
- The comparison with a commit looks at the working tree, not the index, and reports a rename as its old and its new path
- The history of changed paths reports a rename as its old and its new path too, and reading it fails in a repository without a commit
- Rename detection for vanished paths runs with `--no-rename-empty`: empty files are all alike, and git would pair a deleted one with any added one
- Two repositories whose primary checkouts have the same directory name get the same store name

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/cli/repository.ts`](cli/repository.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/folder-moves.ts`](folder-moves.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/test-support.ts`](module-map/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`headCommit`](#interface-headCommit) | function | ×6 | ×5 |  | `packages/memory-store/ts/repo_map/git.ts:210-212` |
| [`repositoryRoot`](#interface-repositoryRoot) | function | ×5 | ×7 | Absolute top-level of the worktree containing `directory`. | `packages/memory-store/ts/repo_map/git.ts:51-54` |
| [`repoStoreName`](#interface-repoStoreName) | function | ×3 | ×2 | Memory-store name of the repository: the primary checkout's directory name. | `packages/memory-store/ts/repo_map/git.ts:227-229` |
| [`trackedFiles`](#interface-trackedFiles) | function | ×3 | ×4 | Tracked files of the index, relative to `repositoryDir`, without submodules. | `packages/memory-store/ts/repo_map/git.ts:62-64` |
| [`trackedFilesAt`](#interface-trackedFilesAt) | function | ×3 | ×4 | File paths of the tree of `commit`, relative to the repository root, without submodules. | `packages/memory-store/ts/repo_map/git.ts:74-76` |
| [`fileBytesAt`](#interface-fileBytesAt) | function | ×2 | ×2 | The bytes of each of `paths` in the tree of `commit`; a path that is no regular file there (missing, a submodule, a… | `packages/memory-store/ts/repo_map/git.ts:117-129` |
| [`GitCommandError`](#interface-GitCommandError) | class | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/git.ts:21` |
| [`RemovedPath`](#interface-RemovedPath) | interface | ×1 | ×4 | A path a commit took away: `movedTo` is its new path when git takes it for a rename, null when it was deleted. | `packages/memory-store/ts/repo_map/git.ts:180-183` |
| [`changedPathsByCommit`](#interface-changedPathsByCommit) | function | ×1 | ×1 | The paths each commit of HEAD's history changed, without merges and in no promised order; relative to the repository… | `packages/memory-store/ts/repo_map/git.ts:166-177` |
| [`changedPathsSince`](#interface-changedPathsSince) | function | ×1 | ×1 | Every path that differs between `commit` and the working tree, and the untracked files git does not ignore; relative to… | `packages/memory-store/ts/repo_map/git.ts:155-163` |
| [`commitHashOf`](#interface-commitHashOf) | function | ×1 | ×1 | The full hash of the commit `commit` names. | `packages/memory-store/ts/repo_map/git.ts:215-218` |
| [`fileContentsAt`](#interface-fileContentsAt) | function | ×1 | ×1 | `fileBytesAt` as text. | `packages/memory-store/ts/repo_map/git.ts:106-114` |
| [`ignoredFilesAt`](#interface-ignoredFilesAt) | function | ×1 | ×2 | Files of the tree of `commit` that match the gitignore patterns of `defaultIgnoreFile` (absolute, on disk; null: none)… | `packages/memory-store/ts/repo_map/git.ts:82-103` |
| [`ignoredTrackedFiles`](#interface-ignoredTrackedFiles) | function | ×1 | ×2 | Tracked paths of the index matching the gitignore patterns of `ignoreFiles` (absolute paths); a later file overrules an… | `packages/memory-store/ts/repo_map/git.ts:67-71` |
| [`primaryCheckoutDir`](#interface-primaryCheckoutDir) | function | ×1 | ×2 | Primary checkout of the repository `directory` belongs to, also from a linked worktree. | `packages/memory-store/ts/repo_map/git.ts:221-224` |
| [`removedPathsByCommit`](#interface-removedPathsByCommit) | function | ×1 | ×1 | What each commit of the first-parent history of `commit` took away, newest first; relative to the repository root. | `packages/memory-store/ts/repo_map/git.ts:186-208` |

<a id="interface-headCommit"></a>

**`headCommit`** · `packages/memory-store/ts/repo_map/git.ts:210-212` · function · ×6 files · ×5 uses

```ts
export function headCommit(repositoryDir: string): Promise<string>
```

<a id="interface-repositoryRoot"></a>

**`repositoryRoot`** · `packages/memory-store/ts/repo_map/git.ts:51-54` · function · ×5 files · ×7 uses

```ts
export async function repositoryRoot(directory: string): Promise<string>
```

Absolute top-level of the worktree containing `directory`.

<a id="interface-repoStoreName"></a>

**`repoStoreName`** · `packages/memory-store/ts/repo_map/git.ts:227-229` · function · ×3 files · ×2 uses

```ts
export async function repoStoreName(directory: string): Promise<string>
```

Memory-store name of the repository: the primary checkout's directory name.

<a id="interface-trackedFiles"></a>

**`trackedFiles`** · `packages/memory-store/ts/repo_map/git.ts:62-64` · function · ×3 files · ×4 uses

```ts
export async function trackedFiles(repositoryDir: string): Promise<string[]>
```

Tracked files of the index, relative to `repositoryDir`, without submodules.

<a id="interface-trackedFilesAt"></a>

**`trackedFilesAt`** · `packages/memory-store/ts/repo_map/git.ts:74-76` · function · ×3 files · ×4 uses

```ts
export async function trackedFilesAt(repositoryDir: string, commit: string): Promise<string[]>
```

File paths of the tree of `commit`, relative to the repository root, without submodules.

<a id="interface-fileBytesAt"></a>

**`fileBytesAt`** · `packages/memory-store/ts/repo_map/git.ts:117-129` · function · ×2 files · ×2 uses

```ts
export async function fileBytesAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, Uint8Array>>
```

The bytes of each of `paths` in the tree of `commit`; a path that is no regular file there (missing, a submodule, a symlink) or holds a newline has no entry.

<a id="interface-GitCommandError"></a>

**`GitCommandError`** · `packages/memory-store/ts/repo_map/git.ts:21` · class · ×1 files · ×1 uses

```ts
export class GitCommandError extends Error
```

<a id="interface-RemovedPath"></a>

**`RemovedPath`** · `packages/memory-store/ts/repo_map/git.ts:180-183` · interface · ×1 files · ×4 uses

```ts
export interface RemovedPath
```

A path a commit took away: `movedTo` is its new path when git takes it for a rename, null when it was deleted.

<a id="interface-changedPathsByCommit"></a>

**`changedPathsByCommit`** · `packages/memory-store/ts/repo_map/git.ts:166-177` · function · ×1 files · ×1 uses

```ts
export async function changedPathsByCommit(repositoryDir: string): Promise<string[][]>
```

The paths each commit of HEAD's history changed, without merges and in no promised order; relative to the repository root. A rename is its old and its new path.

<a id="interface-changedPathsSince"></a>

**`changedPathsSince`** · `packages/memory-store/ts/repo_map/git.ts:155-163` · function · ×1 files · ×1 uses

```ts
export async function changedPathsSince(repositoryDir: string, commit: string): Promise<string[]>
```

Every path that differs between `commit` and the working tree, and the untracked files git does not ignore; relative to
the repository root and sorted. A rename is its old and its new path.

<a id="interface-commitHashOf"></a>

**`commitHashOf`** · `packages/memory-store/ts/repo_map/git.ts:215-218` · function · ×1 files · ×1 uses

```ts
export async function commitHashOf(repositoryDir: string, commit: string): Promise<string>
```

The full hash of the commit `commit` names.

<a id="interface-fileContentsAt"></a>

**`fileContentsAt`** · `packages/memory-store/ts/repo_map/git.ts:106-114` · function · ×1 files · ×1 uses

```ts
export async function fileContentsAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, string>>
```

`fileBytesAt` as text.

<a id="interface-ignoredFilesAt"></a>

**`ignoredFilesAt`** · `packages/memory-store/ts/repo_map/git.ts:82-103` · function · ×1 files · ×2 uses

```ts
export async function ignoredFilesAt(
  repositoryDir: string,
  commit: string,
  ignoreFilePath: string,
  defaultIgnoreFile: string | null,
): Promise<string[]>
```

Files of the tree of `commit` that match the gitignore patterns of `defaultIgnoreFile` (absolute, on disk; null: none)
or of the file `ignoreFilePath` of that same tree, which overrules the defaults and may be missing.

<a id="interface-ignoredTrackedFiles"></a>

**`ignoredTrackedFiles`** · `packages/memory-store/ts/repo_map/git.ts:67-71` · function · ×1 files · ×2 uses

```ts
export async function ignoredTrackedFiles(repositoryDir: string, ignoreFiles: string[], env?: Record<string, string>): Promise<string[]>
```

Tracked paths of the index matching the gitignore patterns of `ignoreFiles` (absolute paths); a later file overrules an earlier one.

<a id="interface-primaryCheckoutDir"></a>

**`primaryCheckoutDir`** · `packages/memory-store/ts/repo_map/git.ts:221-224` · function · ×1 files · ×2 uses

```ts
export async function primaryCheckoutDir(directory: string): Promise<string>
```

Primary checkout of the repository `directory` belongs to, also from a linked worktree.

<a id="interface-removedPathsByCommit"></a>

**`removedPathsByCommit`** · `packages/memory-store/ts/repo_map/git.ts:186-208` · function · ×1 files · ×1 uses

```ts
export async function removedPathsByCommit(repositoryDir: string, commit: string): Promise<RemovedPath[][]>
```

What each commit of the first-parent history of `commit` took away, newest first; relative to the repository root.
