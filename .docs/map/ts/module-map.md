# `ts/module-map`

Computes the repository's module tree and renders it as the module map text, one summary line per directory and file.

Decides which tracked files count (minus tests, `.docs/` files and ignored paths) and reads each file's header comment as its fallback summary line. Also holds the line length limit shared with note summaries and test helpers for temporary git repositories.

## Boundaries

- Rendering is pure; the tree and header reads touch git and disk
- test-support.ts is for tests only; no production code imports it

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`index.ts`](module-map/index.ts.md)               | Composes the repository tree, per-file entries and rendering into the module map text. |
| [`module-lines.ts`](module-map/module-lines.ts.md) | Reads the header comment at the top of a file and cuts it to the one summary line the module map shows. |
| [`render.ts`](module-map/render.ts.md)             | Pure rendering of the module map text and selection of the paths of a narrow map. |
| [`test-support.ts`](module-map/test-support.ts.md) | Test helpers that create temporary git repositories and directories and clean them up. |
| [`tree.ts`](module-map/tree.ts.md)                 | Computes the module tree: tracked files and their folders minus tests, `.docs/` files and ignored paths. |

## Imports from

- [`ts/`](../ts.md)
- [`ts/notes/`](notes.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/notes/`](notes.md)
- [`ts/pages/`](pages.md)
- [`ts/views/`](views.md)
- [`ts/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_LINE_CHARS`](module-map/module-lines.ts.md#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 |  | `ts/module-map/module-lines.ts:17` |
| [`ModuleTree`](module-map/tree.ts.md#interface-ModuleTree) | interface | ×3 | ×9 |  | `ts/module-map/tree.ts:33-36` |
| [`readTree`](module-map/tree.ts.md#interface-readTree) | function | ×3 | ×3 | Read the whole repository's module tree from the index. | `ts/module-map/tree.ts:87-90` |
| [`readTreeAt`](module-map/tree.ts.md#interface-readTreeAt) | function | ×3 | ×3 | The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. | `ts/module-map/tree.ts:99-105` |
| [`isMissingFileError`](module-map/module-lines.ts.md#interface-isMissingFileError) | function | ×2 | ×5 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `ts/module-map/module-lines.ts:150-152` |
| [`paragraphLine`](module-map/module-lines.ts.md#interface-paragraphLine) | function | ×2 | ×2 | The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS. | `ts/module-map/module-lines.ts:107-115` |
| [`HEADER_READ_BYTES`](module-map/module-lines.ts.md#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | A header comment cut off by this limit has no closing mark and counts as none. | `ts/module-map/module-lines.ts:16` |
| [`fileHead`](module-map/module-lines.ts.md#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives… | `ts/module-map/module-lines.ts:145-147` |
| [`headerComment`](module-map/module-lines.ts.md#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `ts/module-map/module-lines.ts:128-136` |
| [`headerLine`](module-map/module-lines.ts.md#interface-headerLine) | function | ×1 | ×1 | The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`. | `ts/module-map/module-lines.ts:139-142` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `ts/module-map/tree.ts:24-26` |
| [`isTestFile`](module-map/tree.ts.md#interface-isTestFile) | function | ×1 | ×2 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `ts/module-map/tree.ts:57-63` |
| [`readGraphFiles`](module-map/tree.ts.md#interface-readGraphFiles) | function | ×1 | ×1 | Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted. | `ts/module-map/tree.ts:93-96` |
| [`readHeadersAt`](module-map/module-lines.ts.md#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `ts/module-map/module-lines.ts:160-172` |
| [`readModuleMap`](module-map/index.ts.md#interface-readModuleMap) | function | ×1 | ×0 | Render the module map of a repository as markdown text. | `ts/module-map/index.ts:20-26` |

**`MAX_LINE_CHARS`** · `ts/module-map/module-lines.ts:17` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

**`ModuleTree`** · `ts/module-map/tree.ts:33-36` · interface · ×3 files · ×9 uses

```ts
export interface ModuleTree
```

**`readTree`** · `ts/module-map/tree.ts:87-90` · function · ×3 files · ×3 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

Read the whole repository's module tree from the index.

**`readTreeAt`** · `ts/module-map/tree.ts:99-105` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit.

**`isMissingFileError`** · `ts/module-map/module-lines.ts:150-152` · function · ×2 files · ×5 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

**`paragraphLine`** · `ts/module-map/module-lines.ts:107-115` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS.

**`HEADER_READ_BYTES`** · `ts/module-map/module-lines.ts:16` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

A header comment cut off by this limit has no closing mark and counts as none.

**`fileHead`** · `ts/module-map/module-lines.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives them.

**`headerComment`** · `ts/module-map/module-lines.ts:128-136` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

**`headerLine`** · `ts/module-map/module-lines.ts:139-142` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`.

**`isRenderedPath`** · `ts/module-map/tree.ts:24-26` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

**`isTestFile`** · `ts/module-map/tree.ts:57-63` · function · ×1 files · ×2 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

**`readGraphFiles`** · `ts/module-map/tree.ts:93-96` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string): Promise<string[]>
```

Every file of the index minus `.docs/` files and what .repomapignore excludes, test files included, sorted.

**`readHeadersAt`** · `ts/module-map/module-lines.ts:160-172` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.

**`readModuleMap`** · `ts/module-map/index.ts:20-26` · function · ×1 files · ×0 uses

```ts
export async function readModuleMap(repositoryDir: string, options: ModuleMapOptions = {}): Promise<string>
```

Render the module map of a repository as markdown text.

- `directories` narrows it to those directories (see selectDirectoryPaths)
