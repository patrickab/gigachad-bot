# `packages/memory-store/ts/repo_map/module-map/tree.ts`

Decides which files and folders of a repository belong to its map and which are left out.

The map covers tracked files without tests, submodules, ignored files and the root's `.docs/` folder. The same rule applies to the working tree and to a past commit, so maps of both are comparable. A second, wider file list serves the import graph behind affected tests and file usage.

Consumes:
- Git's list of tracked files, from the index or a commit
- The default ignore list and the repository's own `.repomapignore`

Provides:
- Mapped paths and excluded paths, sorted, folders ending in `/`
- The rule for what counts as a test file
- The file list of the import graph, of the index or of a commit
- A way for a reader of git's history to record HEAD's reflog as read, so a kept snapshot notices that HEAD moved

Invariants:
- The repository's own ignore file is read last, so its `!pattern` can bring back a file the defaults exclude; for a file in an excluded folder the pattern has to name the folder
- The import graph's list keeps test files and skips the default ignores, and must never change what the map shows
- `.docs/` stays out of the map, so a render committed there never changes a read

Facts:
- An untracked file is not in the map until git's index holds it
- `!pattern` cannot bring back a test file or a `.docs/` file: those are excluded by code
- A folder is listed as excluded when all its files are
- A read of the working tree records the git index (also of a linked worktree) and the repository's ignore file as read, which is how a kept snapshot notices a changed file list
- The import graph's list of a commit applies that commit's `.repomapignore`, and skips the matching, which needs a temporary git index, when the commit has none

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imports

- [`packages/memory-store/ts/repo_map/file-reads.ts`](../file-reads.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](../pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](../views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModuleTree`](#interface-ModuleTree) | interface | ×5 | ×18 | Root-relative sorted paths; a folder ends in "/". | `packages/memory-store/ts/repo_map/module-map/tree.ts:32-36` |
| [`isTestFile`](#interface-isTestFile) | function | ×3 | ×6 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:70-76` |
| [`readTreeAt`](#interface-readTreeAt) | function | ×3 | ×3 | The module tree of the files of `commit`, by the `.repomapignore` of that commit. | `packages/memory-store/ts/repo_map/module-map/tree.ts:127-133` |
| [`readTree`](#interface-readTree) | function | ×2 | ×2 | The module tree of the files in the index. | `packages/memory-store/ts/repo_map/module-map/tree.ts:92-98` |
| [`isRenderedPath`](#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `packages/memory-store/ts/repo_map/module-map/tree.ts:22-24` |
| [`readGraphFiles`](#interface-readGraphFiles) | function | ×1 | ×1 | The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can… | `packages/memory-store/ts/repo_map/module-map/tree.ts:104-109` |
| [`recordHistoryRead`](#interface-recordHistoryRead) | function | ×1 | ×1 | Records, as `recordFileRead` does, that the history of HEAD is about to be read: git's reflog changes with every move… | `packages/memory-store/ts/repo_map/module-map/tree.ts:64-67` |
| [`isDocumentationPath`](#interface-isDocumentationPath) | function | ×0 | ×0 | Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:27-29` |

<a id="interface-ModuleTree"></a>

**`ModuleTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:32-36` · interface · ×5 files · ×18 uses

```ts
export interface ModuleTree
```

Root-relative sorted paths; a folder ends in "/".

<a id="interface-isTestFile"></a>

**`isTestFile`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:70-76` · function · ×3 files · ×6 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

<a id="interface-readTreeAt"></a>

**`readTreeAt`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:127-133` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of the files of `commit`, by the `.repomapignore` of that commit.

<a id="interface-readTree"></a>

**`readTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:92-98` · function · ×2 files · ×2 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

The module tree of the files in the index.

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:22-24` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

<a id="interface-readGraphFiles"></a>

**`readGraphFiles`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:104-109` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string, commit?: string): Promise<string[]>
```

The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can
reach code through a fixture or a generated file. Those of the index, or of `commit`.

<a id="interface-recordHistoryRead"></a>

**`recordHistoryRead`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:64-67` · function · ×1 files · ×1 uses

```ts
export async function recordHistoryRead(repositoryDir: string): Promise<void>
```

Records, as `recordFileRead` does, that the history of HEAD is about to be read: git's reflog changes with every move of HEAD.

<a id="interface-isDocumentationPath"></a>

**`isDocumentationPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:27-29` · function · ×0 files · ×0 uses

```ts
export function isDocumentationPath(path: string): boolean
```

Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder.
