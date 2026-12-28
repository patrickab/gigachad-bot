# `packages/memory-store/ts/repo_map/module-map`

Decides which files belong to a repository's map and reads the comment line at the top of each.

The module map is a repository's file tree with one line per file, the overview a reader starts from to find the file they need. The rule for what counts as a mapped file lives here, and the rest of repo-map (notes, pages, views, the viewer) uses it, so all of them cover the same files.

`tree.ts` takes git's tracked files, from the index or a past commit, which repo-map's git helpers answer without submodules, and drops tests, the root's `.docs/` and whatever the default and the repository's own ignore lists exclude. `module-lines.ts` reads the comment at the top of a file, the line a file without a note shows. Notes, states and the formatted tree come from `notes/` and `views/`; nothing is stored here.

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
| [`module-lines.ts`](module-map/module-lines.ts.md)             | Reads the comment at the top of a file and shortens it to the one line the map shows. |
| [`test-support.ts`](module-map/test-support.ts.md)             | Test helpers for repo-map: throwaway git repositories, temporary directories and commands played within the test. |
| [`tree.ts`](module-map/tree.ts.md)                             | Decides which files and folders of a repository belong to its map and which are left out. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/`](analysis/languages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_LINE_CHARS`](module-map/module-lines.ts.md#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 | The longest line the map shows, also the limit of a summary. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:10` |
| [`ModuleTree`](module-map/tree.ts.md#interface-ModuleTree) | interface | ×3 | ×11 | Root-relative sorted paths; a folder ends in "/". | `packages/memory-store/ts/repo_map/module-map/tree.ts:32-36` |
| [`readTreeAt`](module-map/tree.ts.md#interface-readTreeAt) | function | ×3 | ×3 | The module tree of the files of `commit`, by the `.repomapignore` of that commit. | `packages/memory-store/ts/repo_map/module-map/tree.ts:106-112` |
| [`isMissingFileError`](module-map/module-lines.ts.md#interface-isMissingFileError) | function | ×2 | ×2 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:145-147` |
| [`paragraphLine`](module-map/module-lines.ts.md#interface-paragraphLine) | function | ×2 | ×2 | The first paragraph of `text` as one line, cut to MAX_LINE_CHARS; it ends before a blank line or a list item. A text… | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:102-110` |
| [`readTree`](module-map/tree.ts.md#interface-readTree) | function | ×2 | ×2 | The module tree of the files in the index. | `packages/memory-store/ts/repo_map/module-map/tree.ts:86-92` |
| [`HEADER_READ_BYTES`](module-map/module-lines.ts.md#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | The bytes of a file a header is looked for in; a header block that goes on beyond them counts as none. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:8` |
| [`fileHead`](module-map/module-lines.ts.md#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:140-142` |
| [`headerComment`](module-map/module-lines.ts.md#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:123-131` |
| [`headerLine`](module-map/module-lines.ts.md#interface-headerLine) | function | ×1 | ×1 | The first paragraph of the file's header comment as one line. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:134-137` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `packages/memory-store/ts/repo_map/module-map/tree.ts:22-24` |
| [`isTestFile`](module-map/tree.ts.md#interface-isTestFile) | function | ×1 | ×2 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:64-70` |
| [`playCommand`](module-map/test-support.ts.md#interface-playCommand) | function | ×1 | ×2 | Put a command at `path` that `play` answers within this process; a call from another process fails. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:123-128` |
| [`readGraphFiles`](module-map/tree.ts.md#interface-readGraphFiles) | function | ×1 | ×1 | The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can… | `packages/memory-store/ts/repo_map/module-map/tree.ts:98-103` |
| [`readHeadersAt`](module-map/module-lines.ts.md#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:154-166` |

**`MAX_LINE_CHARS`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:10` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

The longest line the map shows, also the limit of a summary.

**`ModuleTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:32-36` · interface · ×3 files · ×11 uses

```ts
export interface ModuleTree
```

Root-relative sorted paths; a folder ends in "/".

**`readTreeAt`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:106-112` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of the files of `commit`, by the `.repomapignore` of that commit.

**`isMissingFileError`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:145-147` · function · ×2 files · ×2 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

**`paragraphLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:102-110` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The first paragraph of `text` as one line, cut to MAX_LINE_CHARS; it ends before a blank line or a list item. A text starting with a list item gives that item's first line.

**`readTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:86-92` · function · ×2 files · ×2 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

The module tree of the files in the index.

**`HEADER_READ_BYTES`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:8` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

The bytes of a file a header is looked for in; a header block that goes on beyond them counts as none.

**`fileHead`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from.

**`headerComment`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:123-131` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

**`headerLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:134-137` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The first paragraph of the file's header comment as one line.

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:22-24` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

**`isTestFile`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:64-70` · function · ×1 files · ×2 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

**`playCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:123-128` · function · ×1 files · ×2 uses

```ts
export function playCommand(path: string, play: PlayedCommand): void
```

Put a command at `path` that `play` answers within this process; a call from another process fails.

**`readGraphFiles`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:98-103` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string): Promise<string[]>
```

The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can
reach code through a fixture or a generated file.

**`readHeadersAt`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:154-166` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.
