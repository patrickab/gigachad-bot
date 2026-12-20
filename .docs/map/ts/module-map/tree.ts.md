# `ts/module-map/tree.ts`

Computes the module tree: tracked files and their folders minus tests, `.docs/` files and ignored paths.

The index read and the commit read share one rule and differ only in where files and ignored files come from.

Consumes:
- Git helpers of ts/git.ts
- `.repomapignore` in the repository root

Provides:
- readTree, readTreeAt, readGraphFiles, isTestFile, isRenderedPath, isDocumentationPath, ModuleTree

Invariants:
- Folder paths end in `/`; paths are root-relative and sorted
- Test files (*.test.*, *.spec.*, *_test.*, test_*.py, or inside test/tests/__tests__) are left out of the tree
- Every file under the root's `.docs/` is left out of the tree and the graph files: hand-written docs are no part of the map and a committed render never changes a read
- readGraphFiles keeps test files, for the affected-tests import graph only
- A folder emptied by exclusion is listed in `excluded`

## Directory

- [`ts/module-map/`](../module-map.md)

## Imports

- [`ts/git.ts`](../git.ts.md)

## Imported by

- [`ts/affected-tests.ts`](../affected-tests.ts.md)
- [`ts/index.ts`](../index.ts.md)
- [`ts/module-map/index.ts`](index.ts.md)
- [`ts/notes/read.ts`](../notes/read.ts.md)
- [`ts/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`ts/pages/page.ts`](../pages/page.ts.md)
- [`ts/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readTree`](#interface-readTree) | function | ×4 | ×4 | Read the whole repository's module tree from the index. | `ts/module-map/tree.ts:87-90` |
| [`ModuleTree`](#interface-ModuleTree) | interface | ×3 | ×9 |  | `ts/module-map/tree.ts:33-36` |
| [`readTreeAt`](#interface-readTreeAt) | function | ×3 | ×3 | The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. | `ts/module-map/tree.ts:99-105` |
| [`isRenderedPath`](#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `ts/module-map/tree.ts:24-26` |
| [`isTestFile`](#interface-isTestFile) | function | ×1 | ×2 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `ts/module-map/tree.ts:57-63` |
| [`readGraphFiles`](#interface-readGraphFiles) | function | ×1 | ×1 | Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted. | `ts/module-map/tree.ts:93-96` |
| [`isDocumentationPath`](#interface-isDocumentationPath) | function | ×0 | ×0 | Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder. | `ts/module-map/tree.ts:29-31` |

<a id="interface-readTree"></a>

**`readTree`** · `ts/module-map/tree.ts:87-90` · function · ×4 files · ×4 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

Read the whole repository's module tree from the index.

<a id="interface-ModuleTree"></a>

**`ModuleTree`** · `ts/module-map/tree.ts:33-36` · interface · ×3 files · ×9 uses

```ts
export interface ModuleTree
```

<a id="interface-readTreeAt"></a>

**`readTreeAt`** · `ts/module-map/tree.ts:99-105` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit.

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `ts/module-map/tree.ts:24-26` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

<a id="interface-isTestFile"></a>

**`isTestFile`** · `ts/module-map/tree.ts:57-63` · function · ×1 files · ×2 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

<a id="interface-readGraphFiles"></a>

**`readGraphFiles`** · `ts/module-map/tree.ts:93-96` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string): Promise<string[]>
```

Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted.

<a id="interface-isDocumentationPath"></a>

**`isDocumentationPath`** · `ts/module-map/tree.ts:29-31` · function · ×0 files · ×0 uses

```ts
export function isDocumentationPath(path: string): boolean
```

Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder.
