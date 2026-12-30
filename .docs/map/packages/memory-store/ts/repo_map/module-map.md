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
| [`test-support.ts`](module-map/test-support.ts.md)             | Test helpers for repo-map: throwaway repositories, stored notes and overviews, and commands played within the test. |
| [`tree.ts`](module-map/tree.ts.md)                             | Decides which files and folders of a repository belong to its map and which are left out. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/`](analysis/languages.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/pages/`](pages.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModuleTree`](module-map/tree.ts.md#interface-ModuleTree) | interface | ×5 | ×18 | Root-relative sorted paths; a folder ends in "/". | `packages/memory-store/ts/repo_map/module-map/tree.ts:32-36` |
| [`MAX_LINE_CHARS`](module-map/module-lines.ts.md#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 | The longest line the map shows, also the limit of a summary. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:11` |
| [`isTestFile`](module-map/tree.ts.md#interface-isTestFile) | function | ×3 | ×6 | Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder. | `packages/memory-store/ts/repo_map/module-map/tree.ts:70-76` |
| [`readTreeAt`](module-map/tree.ts.md#interface-readTreeAt) | function | ×3 | ×3 | The module tree of the files of `commit`, by the `.repomapignore` of that commit. | `packages/memory-store/ts/repo_map/module-map/tree.ts:127-133` |
| [`paragraphLine`](module-map/module-lines.ts.md#interface-paragraphLine) | function | ×2 | ×2 | The first paragraph of `text` as one line, cut to MAX_LINE_CHARS; it ends before a blank line or a list item. A text… | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:101-109` |
| [`readTree`](module-map/tree.ts.md#interface-readTree) | function | ×2 | ×2 | The module tree of the files in the index. | `packages/memory-store/ts/repo_map/module-map/tree.ts:92-98` |
| [`CommandResult`](module-map/test-support.ts.md#interface-CommandResult) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/module-map/test-support.ts:29-33` |
| [`HEADER_READ_BYTES`](module-map/module-lines.ts.md#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | The bytes of a file a header is looked for in; a header block that goes on beyond them counts as none. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:9` |
| [`fileHead`](module-map/module-lines.ts.md#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:129-131` |
| [`headerComment`](module-map/module-lines.ts.md#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:112-120` |
| [`headerLine`](module-map/module-lines.ts.md#interface-headerLine) | function | ×1 | ×1 | The first paragraph of the file's header comment as one line. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:123-126` |
| [`isRenderedPath`](module-map/tree.ts.md#interface-isRenderedPath) | function | ×1 | ×0 | Whether the repository-relative POSIX `path` is a file the map render writes at its default location. | `packages/memory-store/ts/repo_map/module-map/tree.ts:22-24` |
| [`playCommand`](module-map/test-support.ts.md#interface-playCommand) | function | ×1 | ×2 | Put a command at `path` that `play` answers within this process; a call from another process fails. | `packages/memory-store/ts/repo_map/module-map/test-support.ts:178-183` |
| [`readGraphFiles`](module-map/tree.ts.md#interface-readGraphFiles) | function | ×1 | ×1 | The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can… | `packages/memory-store/ts/repo_map/module-map/tree.ts:104-109` |
| [`readHeadersAt`](module-map/module-lines.ts.md#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:138-150` |
| [`recordHistoryRead`](module-map/tree.ts.md#interface-recordHistoryRead) | function | ×1 | ×1 | Records, as `recordFileRead` does, that the history of HEAD is about to be read: git's reflog changes with every move… | `packages/memory-store/ts/repo_map/module-map/tree.ts:64-67` |

**`ModuleTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:32-36` · interface · ×5 files · ×18 uses

```ts
export interface ModuleTree
```

Root-relative sorted paths; a folder ends in "/".

**`MAX_LINE_CHARS`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:11` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

The longest line the map shows, also the limit of a summary.

**`isTestFile`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:70-76` · function · ×3 files · ×6 uses

```ts
export function isTestFile(file: string): boolean
```

Whether `file` is a test: named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, or inside a test folder.

**`readTreeAt`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:127-133` · function · ×3 files · ×3 uses

```ts
export async function readTreeAt(repositoryDir: string, commit: string): Promise<ModuleTree>
```

The module tree of the files of `commit`, by the `.repomapignore` of that commit.

**`paragraphLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:101-109` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The first paragraph of `text` as one line, cut to MAX_LINE_CHARS; it ends before a blank line or a list item. A text starting with a list item gives that item's first line.

**`readTree`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:92-98` · function · ×2 files · ×2 uses

```ts
export async function readTree(repositoryDir: string): Promise<ModuleTree>
```

The module tree of the files in the index.

**`CommandResult`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:29-33` · interface · ×1 files · ×1 uses

```ts
export interface CommandResult
```

**`HEADER_READ_BYTES`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:9` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

The bytes of a file a header is looked for in; a header block that goes on beyond them counts as none.

**`fileHead`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:129-131` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from.

**`headerComment`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:112-120` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

**`headerLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:123-126` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The first paragraph of the file's header comment as one line.

**`isRenderedPath`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:22-24` · function · ×1 files · ×0 uses

```ts
export function isRenderedPath(path: string): boolean
```

Whether the repository-relative POSIX `path` is a file the map render writes at its default location.

**`playCommand`** · `packages/memory-store/ts/repo_map/module-map/test-support.ts:178-183` · function · ×1 files · ×2 uses

```ts
export function playCommand(path: string, play: PlayedCommand): void
```

Put a command at `path` that `play` answers within this process; a call from another process fails.

**`readGraphFiles`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:104-109` · function · ×1 files · ×1 uses

```ts
export async function readGraphFiles(repositoryDir: string, commit?: string): Promise<string[]>
```

The files of the import graph, sorted: test files are kept and the default ignore list is not applied, since a test can
reach code through a fixture or a generated file. Those of the index, or of `commit`.

**`readHeadersAt`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:138-150` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.

**`recordHistoryRead`** · `packages/memory-store/ts/repo_map/module-map/tree.ts:64-67` · function · ×1 files · ×1 uses

```ts
export async function recordHistoryRead(repositoryDir: string): Promise<void>
```

Records, as `recordFileRead` does, that the history of HEAD is about to be read: git's reflog changes with every move of HEAD.
