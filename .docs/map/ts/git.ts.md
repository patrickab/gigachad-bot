# `ts/git.ts`

The only code that starts git processes: tracked files, commit contents, changes since a commit and checkout names.

All helpers read only and throw on a failing git call. Reads at a commit use a fixed number of git processes regardless of path count and never touch the repository's index, working tree or refs.

Consumes:
- The git executable via Bun.spawn

Provides:
- repositoryRoot, primaryCheckoutDir, repoStoreName, headCommit
- trackedFiles, trackedFilesAt, ignoredTrackedFiles, ignoredFilesAt
- fileContentsAt, fileBytesAt (regular files only; paths with newlines skipped)
- changedPathsSince (diff against the working tree plus untracked non-ignored files)

Invariants:
- Paths under the top-level `.repo-map/` are never reported as tracked
- ignoredFilesAt matches patterns against a temporary index file, leaving the real index untouched
- A symlink has no bytes entry in fileBytesAt

State:
- Creates and removes a temporary directory only in ignoredFilesAt

## Directory

- [`ts/`](../ts.md)

## Imported by

- [`ts/affected-tests.ts`](affected-tests.ts.md)
- [`ts/cli/repository.ts`](cli/repository.ts.md)
- [`ts/index.ts`](index.ts.md)
- [`ts/module-map/module-lines.ts`](module-map/module-lines.ts.md)
- [`ts/module-map/tree.ts`](module-map/tree.ts.md)
- [`ts/notes/read.ts`](notes/read.ts.md)
- [`ts/pages/page.ts`](pages/page.ts.md)
- [`ts/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`repoStoreName`](#interface-repoStoreName) | function | ×3 | ×2 | Memory-store name of the repository: the primary checkout's directory name. | `ts/git.ts:178-180` |
| [`repositoryRoot`](#interface-repositoryRoot) | function | ×3 | ×3 | Absolute top-level of the worktree containing `directory`. | `ts/git.ts:63-66` |
| [`fileBytesAt`](#interface-fileBytesAt) | function | ×2 | ×2 | The bytes of each of `paths` in the tree of `commit`; a path that is no regular file of the tree (missing, a submodule,… | `ts/git.ts:119-130` |
| [`headCommit`](#interface-headCommit) | function | ×2 | ×2 | Full 40-character sha of HEAD. | `ts/git.ts:166-169` |
| [`changedPathsSince`](#interface-changedPathsSince) | function | ×1 | ×1 | Every path whose content differs between `commit` and the working tree (added, changed, deleted; a rename is its old… | `ts/git.ts:155-163` |
| [`ignoredFilesAt`](#interface-ignoredFilesAt) | function | ×1 | ×1 | Files of the tree of `commit` that match the gitignore patterns of the file `ignoreFilePath` of that same tree; [] when… | `ts/git.ts:89-105` |
| [`ignoredTrackedFiles`](#interface-ignoredTrackedFiles) | function | ×1 | ×1 | Tracked paths of the index matching the gitignore patterns of `ignoreFile` (absolute; must exist). | `ts/git.ts:79-81` |
| [`primaryCheckoutDir`](#interface-primaryCheckoutDir) | function | ×1 | ×2 | Primary checkout of the repository `directory` belongs to, also from a linked worktree. | `ts/git.ts:172-175` |
| [`trackedFiles`](#interface-trackedFiles) | function | ×1 | ×1 | Tracked paths of the index, relative to `repositoryDir`, without left-over store files. | `ts/git.ts:74-76` |
| [`trackedFilesAt`](#interface-trackedFilesAt) | function | ×1 | ×1 | File paths of the tree of `commit`, relative to the repository root, without left-over store files. | `ts/git.ts:84-86` |
| [`fileContentsAt`](#interface-fileContentsAt) | function | ×0 | ×0 | The content of each of `paths` in the tree of `commit` as text; a path that is no file of the tree has no entry (see… | `ts/git.ts:108-116` |

<a id="interface-repoStoreName"></a>

**`repoStoreName`** · `ts/git.ts:178-180` · function · ×3 files · ×2 uses

```ts
export async function repoStoreName(directory: string): Promise<string>
```

Memory-store name of the repository: the primary checkout's directory name.

<a id="interface-repositoryRoot"></a>

**`repositoryRoot`** · `ts/git.ts:63-66` · function · ×3 files · ×3 uses

```ts
export async function repositoryRoot(directory: string): Promise<string>
```

Absolute top-level of the worktree containing `directory`.

<a id="interface-fileBytesAt"></a>

**`fileBytesAt`** · `ts/git.ts:119-130` · function · ×2 files · ×2 uses

```ts
export async function fileBytesAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, Uint8Array>>
```

The bytes of each of `paths` in the tree of `commit`; a path that is no regular file of the tree (missing, a submodule, a symlink) has no entry. Paths with a newline are skipped: they break the line protocol of `cat-file --batch`.

<a id="interface-headCommit"></a>

**`headCommit`** · `ts/git.ts:166-169` · function · ×2 files · ×2 uses

```ts
export async function headCommit(repositoryDir: string): Promise<string>
```

Full 40-character sha of HEAD.

<a id="interface-changedPathsSince"></a>

**`changedPathsSince`** · `ts/git.ts:155-163` · function · ×1 files · ×1 uses

```ts
export async function changedPathsSince(repositoryDir: string, commit: string): Promise<string[]>
```

Every path whose content differs between `commit` and the working tree (added, changed, deleted; a rename is its old
and its new path), plus the untracked files git does not ignore; relative to the repository root, sorted, each once.

<a id="interface-ignoredFilesAt"></a>

**`ignoredFilesAt`** · `ts/git.ts:89-105` · function · ×1 files · ×1 uses

```ts
export async function ignoredFilesAt(repositoryDir: string, commit: string, ignoreFilePath: string): Promise<string[]>
```

Files of the tree of `commit` that match the gitignore patterns of the file `ignoreFilePath` of that same tree; [] when the tree has no such file.

<a id="interface-ignoredTrackedFiles"></a>

**`ignoredTrackedFiles`** · `ts/git.ts:79-81` · function · ×1 files · ×1 uses

```ts
export async function ignoredTrackedFiles(repositoryDir: string, ignoreFile: string): Promise<string[]>
```

Tracked paths of the index matching the gitignore patterns of `ignoreFile` (absolute; must exist).

<a id="interface-primaryCheckoutDir"></a>

**`primaryCheckoutDir`** · `ts/git.ts:172-175` · function · ×1 files · ×2 uses

```ts
export async function primaryCheckoutDir(directory: string): Promise<string>
```

Primary checkout of the repository `directory` belongs to, also from a linked worktree.

<a id="interface-trackedFiles"></a>

**`trackedFiles`** · `ts/git.ts:74-76` · function · ×1 files · ×1 uses

```ts
export async function trackedFiles(repositoryDir: string): Promise<string[]>
```

Tracked paths of the index, relative to `repositoryDir`, without left-over store files.

<a id="interface-trackedFilesAt"></a>

**`trackedFilesAt`** · `ts/git.ts:84-86` · function · ×1 files · ×1 uses

```ts
export async function trackedFilesAt(repositoryDir: string, commit: string): Promise<string[]>
```

File paths of the tree of `commit`, relative to the repository root, without left-over store files.

<a id="interface-fileContentsAt"></a>

**`fileContentsAt`** · `ts/git.ts:108-116` · function · ×0 files · ×0 uses

```ts
export async function fileContentsAt(
  repositoryDir: string,
  commit: string,
  paths: readonly string[],
): Promise<Map<string, string>>
```

The content of each of `paths` in the tree of `commit` as text; a path that is no file of the tree has no entry (see fileBytesAt).
