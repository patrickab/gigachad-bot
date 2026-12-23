# `packages/memory-store/ts/repo_map/module-map/tree.ts`

The tree of the module map: every tracked file and its folders, minus test files and what .repomapignore excludes.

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
| [`readTree`](#interface-readTree) | function | ×4 | ×4 | Read the whole repository's module tree from the index. | `packages/memory-store/ts/repo_map/module-map/tree.ts:85-88` |
| [`ModuleTree`](#interface-ModuleTree) | interface | ×3 | ×9 |  | `packages/memory-store/ts/repo_map/module-map/tree.ts:34-37` |
| [`readTreeAt`](#interface-readTreeAt) | function | ×3 | ×3 | The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. | `packages/memory-store/ts/repo_map/module-map/tree.ts:97-103` |
| [`isRenderedPath`](#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `packages/memory-store/ts/repo_map/module-map/tree.ts:25-27` |
| [`isTestFile`](#interface-isTestFile) | function | ×1 | ×2 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:55-61` |
| [`readGraphFiles`](#interface-readGraphFiles) | function | ×1 | ×1 | Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted. | `packages/memory-store/ts/repo_map/module-map/tree.ts:91-94` |
| [`isDocumentationPath`](#interface-isDocumentationPath) | function | ×0 | ×0 | Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:30-32` |

<a id="interface-readTree"></a>

**`readTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:85-88` · function · ×4 files · ×4 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

Read the whole repository's module tree from the index.

<a id="interface-ModuleTree"></a>

**`ModuleTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:34-37` · interface · ×3 files · ×9 uses

```ts
export interface ModuleTree
```

<a id="interface-readTreeAt"></a>

**`readTreeAt`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:97-103` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit.

<a id="interface-isRenderedPath"></a>

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:25-27` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

<a id="interface-isTestFile"></a>

**`isTestFile`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:55-61` · function · ×1 files · ×2 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

<a id="interface-readGraphFiles"></a>

**`readGraphFiles`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:91-94` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string): Promise<string[]>
```

Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted.

<a id="interface-isDocumentationPath"></a>

**`isDocumentationPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:30-32` · function · ×0 files · ×0 uses

```ts
export function isDocumentationPath(path: string): boolean
```

Whether the repository-relative POSIX `path` lies under the root's `.docs/` folder.
