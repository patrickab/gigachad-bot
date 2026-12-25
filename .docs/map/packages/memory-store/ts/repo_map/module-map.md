# `packages/memory-store/ts/repo_map/module-map`

Builds the module map, a repository's file tree with one line per file, and decides which files belong to it.

The module map is the overview a reader starts from to find the file they need. The rule for what counts as a mapped file also lives here, and the rest of repo-map (notes, pages, views, the viewer) uses it, so all of them cover the same files.

`tree.ts` takes git's tracked files, from the index or a past commit, which repo-map's git helpers answer without submodules, and drops tests, the root's `.docs/` and whatever the default and the repository's own ignore lists exclude. Each remaining file gets its line from its note or, without one, from the comment at its top, together with a marker for the note's state; a file with neither gets just the marker for unexplored. `render.ts` formats the result as an indented tree, for the whole repository or for some directories. Nothing is stored here: every read derives the map anew.

## Boundaries

- Rendered output under `.docs/` stays out of the map, so committing a render never changes a read
- The wider file list for the import graph keeps test files and must never change what the map shows

## Where to change

- Leave a kind of file out of every repository's map by default: `packages/memory-store/ts/repo_map/module-map/default.repomapignore`
- Change what counts as a test file or which files are excluded by code: `packages/memory-store/ts/repo_map/module-map/tree.ts`
- Read header comments of another file type: `packages/memory-store/ts/repo_map/module-map/module-lines.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`default.repomapignore`](module-map/default.repomapignore.md) | Default list of files left out of every repository's map, such as lockfiles, generated code and images. |
| [`index.ts`](module-map/index.ts.md)                           | Produces the module map: the repository's file tree with one summary line and note state per file. |
| [`module-lines.ts`](module-map/module-lines.ts.md)             | Reads the comment at the top of a file and shortens it to the one line the map shows. |
| [`render.ts`](module-map/render.ts.md)                         | Formats the module map as an indented text tree and picks the lines of a map narrowed to some directories. |
| [`test-support.ts`](module-map/test-support.ts.md)             | Test helpers for repo-map: throwaway git repositories, temporary directories and commands played within the test. |
| [`tree.ts`](module-map/tree.ts.md)                             | Decides which files and folders of a repository belong to its map and which are left out. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/`](analysis/languages.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)
- [`packages/memory-store/ts/repo_map/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_LINE_CHARS`](module-map/module-lines.ts.md#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:17` |
| [`ModuleTree`](module-map/tree.ts.md#interface-ModuleTree) | interface | ×3 | ×11 |  | `packages/memory-store/ts/repo_map/module-map/tree.ts:38-41` |
| [`readTree`](module-map/tree.ts.md#interface-readTree) | function | ×3 | ×3 | Read the whole repository's module tree from the index. | `packages/memory-store/ts/repo_map/module-map/tree.ts:82-87` |
| [`readTreeAt`](module-map/tree.ts.md#interface-readTreeAt) | function | ×3 | ×3 | The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit. | `packages/memory-store/ts/repo_map/module-map/tree.ts:98-104` |
| [`isMissingFileError`](module-map/module-lines.ts.md#interface-isMissingFileError) | function | ×2 | ×5 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:150-152` |
| [`paragraphLine`](module-map/module-lines.ts.md#interface-paragraphLine) | function | ×2 | ×2 | The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:107-115` |
| [`HEADER_READ_BYTES`](module-map/module-lines.ts.md#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | A header comment cut off by this limit has no closing mark and counts as none. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:16` |
| [`fileHead`](module-map/module-lines.ts.md#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives… | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:145-147` |
| [`headerComment`](module-map/module-lines.ts.md#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:128-136` |
| [`headerLine`](module-map/module-lines.ts.md#interface-headerLine) | function | ×1 | ×1 | The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:139-142` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `packages/memory-store/ts/repo_map/module-map/tree.ts:29-31` |
| [`isTestFile`](module-map/tree.ts.md#interface-isTestFile) | function | ×1 | ×2 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:59-65` |
| [`playCommand`](module-map/test-support.ts.md#interface-playCommand) | function | ×1 | ×2 | Put a command at `path` that `play` answers within this process; only a call from this process reaches it. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:130-135` |
| [`readGraphFiles`](module-map/tree.ts.md#interface-readGraphFiles) | function | ×1 | ×1 | Every file of the index minus `.docs/` files and what the repository's .repomapignore excludes, test files included,… | `packages/memory-store/ts/repo_map/module-map/tree.ts:90-95` |
| [`readHeadersAt`](module-map/module-lines.ts.md#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:160-172` |
| [`readModuleMap`](module-map/index.ts.md#interface-readModuleMap) | function | ×1 | ×0 | Render the module map of a repository as markdown text. | `packages/memory-store/ts/repo_map/module-map/index.ts:20-26` |

**`MAX_LINE_CHARS`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:17` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

**`ModuleTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:38-41` · interface · ×3 files · ×11 uses

```ts
export interface ModuleTree
```

**`readTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:82-87` · function · ×3 files · ×3 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

Read the whole repository's module tree from the index.

**`readTreeAt`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:98-104` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of `commit`: the rule of readTree on the tree and the .repomapignore of that commit.

**`isMissingFileError`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:150-152` · function · ×2 files · ×5 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

**`paragraphLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:107-115` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS.

**`HEADER_READ_BYTES`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:16` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

A header comment cut off by this limit has no closing mark and counts as none.

**`fileHead`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives them.

**`headerComment`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:128-136` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

**`headerLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:139-142` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`.

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:29-31` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

**`isTestFile`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:59-65` · function · ×1 files · ×2 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

**`playCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:130-135` · function · ×1 files · ×2 uses

```ts
export function playCommand(path: string, play: PlayedCommand): void
```

Put a command at `path` that `play` answers within this process; only a call from this process reaches it.

**`readGraphFiles`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:90-95` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string): Promise<string[]>
```

Every file of the index minus `.docs/` files and what the repository's .repomapignore excludes, test files included, sorted.

**`readHeadersAt`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:160-172` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.

**`readModuleMap`** · `packages/memory-store/ts/repo_map/module-map/index.ts:20-26` · function · ×1 files · ×0 uses

```ts
export async function readModuleMap(repositoryDir: string, options: ModuleMapOptions = {}): Promise<string>
```

Render the module map of a repository as markdown text.

- `directories` narrows it to those directories (see selectDirectoryPaths)
