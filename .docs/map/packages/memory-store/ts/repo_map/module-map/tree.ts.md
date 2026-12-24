# `packages/memory-store/ts/repo_map/module-map/tree.ts`

Decides which files and folders of a repository belong to its map and which are left out.

The map covers tracked files without tests, submodules, ignored files and the root's `.docs/` folder. The same rule applies to the working tree and to a past commit, so maps of both are comparable. A second, wider file list serves the import graph that finds affected tests.

Consumes:
- Git's list of tracked files, from the index or a commit
- The default ignore list and the repository's own `.repomapignore`

Provides:
- Mapped paths and excluded paths, sorted, folders ending in `/`
- The rule for what counts as a test file

Invariants:
- The repository's own ignore file is read last, so its `!pattern` can bring back a file the defaults exclude; for a file in an excluded folder the pattern has to name the folder
- The import graph's list keeps test files and skips the default ignores, and must never change what the map shows
- `.docs/` stays out of the map, so a render committed there never changes a read

Facts:
- An untracked file is not in the map until git's index holds it
- `!pattern` cannot bring back a test file or a `.docs/` file: those are excluded by code
- A folder is listed as excluded when all its files are

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](../analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readTree`](#interface-readTree) | function | ×4 | ×4 | Read the whole repository's module tree from the index. | `packages/memory-store/ts/repo_map/module-map/tree.ts:82-87` |
| [`ModuleTree`](#interface-ModuleTree) | interface | ×3 | ×10 |  | `packages/memory-store/ts/repo_map/module-map/tree.ts:38-41` |
| [`readTreeAt`](#interface-readTreeAt) | function | ×3 | ×3 | The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. | `packages/memory-store/ts/repo_map/module-map/tree.ts:98-104` |
| [`isRenderedPath`](#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `packages/memory-store/ts/repo_map/module-map/tree.ts:29-31` |
| [`isTestFile`](#interface-isTestFile) | function | ×1 | ×2 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:59-65` |
| [`readGraphFiles`](#interface-readGraphFiles) | function | ×1 | ×1 | Every file of the index minus `.docs/` files and what the repository's .repomapignore excludes, test files included,… | `packages/memory-store/ts/repo_map/module-map/tree.ts:90-95` |
| [`isDocumentationPath`](#interface-isDocumentationPath) | function | ×0 | ×0 | Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:34-36` |

<a id="interface-readTree"></a>

**`readTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:82-87` · function · ×4 files · ×4 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

Read the whole repository's module tree from the index.

<a id="interface-ModuleTree"></a>

**`ModuleTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:38-41` · interface · ×3 files · ×10 uses

```ts
export interface ModuleTree
```

<a id="interface-readTreeAt"></a>

**`readTreeAt`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:98-104` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit.

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:29-31` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

<a id="interface-isTestFile"></a>

**`isTestFile`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:59-65` · function · ×1 files · ×2 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

<a id="interface-readGraphFiles"></a>

**`readGraphFiles`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:90-95` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string): Promise<string[]>
```

Every file of the index minus `.docs/` files and what the repository's .repomapignore excludes, test files included, sorted.

<a id="interface-isDocumentationPath"></a>

**`isDocumentationPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:34-36` · function · ×0 files · ×0 uses

```ts
export function isDocumentationPath(path: string): boolean
```

Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder.
