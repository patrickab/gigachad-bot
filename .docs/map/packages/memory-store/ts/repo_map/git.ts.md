# `packages/memory-store/ts/repo_map/git.ts`

All git access of the repository map: lists files, reads them at a commit and finds what changed.

Keeps the map's git calls in one place, so the rest of the map works with paths and contents and does not start git itself. It serves reads of the working tree, of an earlier commit and of the history.

Consumes:
- The `git` program on the PATH, started through Bun

Provides:
- Tracked files of the index or of a commit, without submodules
- File contents at a commit, for many paths in one call
- The paths that differ between a commit and the working tree, with the untracked files git does not ignore
- The paths each commit of HEAD's history changed, without merges and in no promised order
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
- The history reports a rename as its old and its new path too, and reading it fails in a repository without a commit
- Two repositories whose primary checkouts have the same directory name get the same store name

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/cli/repository.ts`](cli/repository.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`headCommit`](#interface-headCommit) | function | ×4 | ×3 | Full 40-character sha of HEAD. | `packages/memory-store/ts/repo_map/git.ts:189-192` |
| [`repoStoreName`](#interface-repoStoreName) | function | ×4 | ×3 | Memory-store name of the repository: the primary checkout's directory name. | `packages/memory-store/ts/repo_map/git.ts:201-203` |
| [`repositoryRoot`](#interface-repositoryRoot) | function | ×3 | ×4 | Absolute top-level of the worktree containing `directory`. | `packages/memory-store/ts/repo_map/git.ts:63-66` |
| [`fileBytesAt`](#interface-fileBytesAt) | function | ×2 | ×2 | The bytes of each of `paths` in the tree of `commit`; a path that is no regular file of the tree (missing, a submodule,… | `packages/memory-store/ts/repo_map/git.ts:128-139` |
| [`trackedFiles`](#interface-trackedFiles) | function | ×2 | ×3 | Tracked files of the index, relative to `repositoryDir`, without submodules. | `packages/memory-store/ts/repo_map/git.ts:74-76` |
| [`changedPathsByCommit`](#interface-changedPathsByCommit) | function | ×1 | ×1 | The paths each commit of HEAD's history changed (added, changed, deleted; a rename is its old and its new path),… | `packages/memory-store/ts/repo_map/git.ts:175-186` |
| [`changedPathsSince`](#interface-changedPathsSince) | function | ×1 | ×1 | Every path whose content differs between `commit` and the working tree (added, changed, deleted; a rename is its old… | `packages/memory-store/ts/repo_map/git.ts:164-172` |
| [`ignoredFilesAt`](#interface-ignoredFilesAt) | function | ×1 | ×1 | Files of the tree of `commit` that match the gitignore patterns of `defaultIgnoreFile` (absolute, on disk) or of the… | `packages/memory-store/ts/repo_map/git.ts:94-114` |
| [`ignoredTrackedFiles`](#interface-ignoredTrackedFiles) | function | ×1 | ×2 | Tracked paths of the index matching the gitignore patterns of `ignoreFiles` (absolute; must exist); a later file… | `packages/memory-store/ts/repo_map/git.ts:79-83` |
| [`primaryCheckoutDir`](#interface-primaryCheckoutDir) | function | ×1 | ×2 | Primary checkout of the repository `directory` belongs to, also from a linked worktree. | `packages/memory-store/ts/repo_map/git.ts:195-198` |
| [`trackedFilesAt`](#interface-trackedFilesAt) | function | ×1 | ×1 | File paths of the tree of `commit`, relative to the repository root, without submodules. | `packages/memory-store/ts/repo_map/git.ts:86-88` |
| [`fileContentsAt`](#interface-fileContentsAt) | function | ×0 | ×0 | The content of each of `paths` in the tree of `commit` as text; a path that is no file of the tree has no entry (see… | `packages/memory-store/ts/repo_map/git.ts:117-125` |

<a id="interface-headCommit"></a>

**`headCommit`** · `packages/memory-store/ts/repo_map/git.ts:189-192` · function · ×4 files · ×3 uses

```ts
export async function headCommit(repositoryDir: string): Promise<string>
```

Full 40-character sha of HEAD.

<a id="interface-repoStoreName"></a>

**`repoStoreName`** · `packages/memory-store/ts/repo_map/git.ts:201-203` · function · ×4 files · ×3 uses

```ts
export async function repoStoreName(directory: string): Promise<string>
```

Memory-store name of the repository: the primary checkout's directory name.

<a id="interface-repositoryRoot"></a>

**`repositoryRoot`** · `packages/memory-store/ts/repo_map/git.ts:63-66` · function · ×3 files · ×4 uses

```ts
export async function repositoryRoot(directory: string): Promise<string>
```

Absolute top-level of the worktree containing `directory`.

<a id="interface-fileBytesAt"></a>

**`fileBytesAt`** · `packages/memory-store/ts/repo_map/git.ts:128-139` · function · ×2 files · ×2 uses

```ts
export async function fileBytesAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, Uint8Array>>
```

The bytes of each of `paths` in the tree of `commit`; a path that is no regular file of the tree (missing, a submodule, a symlink) has no entry. Paths with a newline are skipped: they break the line protocol of `cat-file --batch`.

<a id="interface-trackedFiles"></a>

**`trackedFiles`** · `packages/memory-store/ts/repo_map/git.ts:74-76` · function · ×2 files · ×3 uses

```ts
export async function trackedFiles(repositoryDir: string): Promise<string[]>
```

Tracked files of the index, relative to `repositoryDir`, without submodules.

<a id="interface-changedPathsByCommit"></a>

**`changedPathsByCommit`** · `packages/memory-store/ts/repo_map/git.ts:175-186` · function · ×1 files · ×1 uses

```ts
export async function changedPathsByCommit(repositoryDir: string): Promise<string[][]>
```

The paths each commit of HEAD's history changed (added, changed, deleted; a rename is its old and its new path), without merges, in no promised order; relative to the repository root.

<a id="interface-changedPathsSince"></a>

**`changedPathsSince`** · `packages/memory-store/ts/repo_map/git.ts:164-172` · function · ×1 files · ×1 uses

```ts
export async function changedPathsSince(repositoryDir: string, commit: string): Promise<string[]>
```

Every path whose content differs between `commit` and the working tree (added, changed, deleted; a rename is its old
and its new path), plus the untracked files git does not ignore; relative to the repository root, sorted, each once.

<a id="interface-ignoredFilesAt"></a>

**`ignoredFilesAt`** · `packages/memory-store/ts/repo_map/git.ts:94-114` · function · ×1 files · ×1 uses

```ts
export async function ignoredFilesAt(
  repositoryDir: string,
  commit: string,
  ignoreFilePath: string,
  defaultIgnoreFile: string,
): Promise<string[]>
```

Files of the tree of `commit` that match the gitignore patterns of `defaultIgnoreFile` (absolute, on disk) or of the
file `ignoreFilePath` of that same tree, which overrules the defaults and may be missing.

<a id="interface-ignoredTrackedFiles"></a>

**`ignoredTrackedFiles`** · `packages/memory-store/ts/repo_map/git.ts:79-83` · function · ×1 files · ×2 uses

```ts
export async function ignoredTrackedFiles(repositoryDir: string, ignoreFiles: string[], env?: Record<string, string>): Promise<string[]>
```

Tracked paths of the index matching the gitignore patterns of `ignoreFiles` (absolute; must exist); a later file overrules an earlier one.

<a id="interface-primaryCheckoutDir"></a>

**`primaryCheckoutDir`** · `packages/memory-store/ts/repo_map/git.ts:195-198` · function · ×1 files · ×2 uses

```ts
export async function primaryCheckoutDir(directory: string): Promise<string>
```

Primary checkout of the repository `directory` belongs to, also from a linked worktree.

<a id="interface-trackedFilesAt"></a>

**`trackedFilesAt`** · `packages/memory-store/ts/repo_map/git.ts:86-88` · function · ×1 files · ×1 uses

```ts
export async function trackedFilesAt(repositoryDir: string, commit: string): Promise<string[]>
```

File paths of the tree of `commit`, relative to the repository root, without submodules.

<a id="interface-fileContentsAt"></a>

**`fileContentsAt`** · `packages/memory-store/ts/repo_map/git.ts:117-125` · function · ×0 files · ×0 uses

```ts
export async function fileContentsAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, string>>
```

The content of each of `paths` in the tree of `commit` as text; a path that is no file of the tree has no entry (see fileBytesAt).
