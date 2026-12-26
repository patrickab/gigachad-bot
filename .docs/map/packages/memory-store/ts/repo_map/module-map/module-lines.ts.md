# `packages/memory-store/ts/repo_map/module-map/module-lines.ts`

Reads the comment at the top of a file and shortens it to the one line the map shows.

A file's own header comment describes it where no note exists, so the map is useful before anyone writes notes. This file finds that comment across many file types and cuts its first paragraph to one line.

Consumes:
- File content, from text or at a commit through git

Provides:
- The whole header comment, its one-line form, and the same shortening for any other text
- The 120-character limit that also bounds a note's summary

Invariants:
- Only the first 16,384 bytes count, on disk and at a commit alike, so the same content always gives the same header

Facts:
- Comment syntax goes by extension: an unlisted extension means no header, even when the file starts with `#` lines
- A file without an extension, dotfiles included, is read with `#` comments
- A block comment that does not close within the read limit counts as no header
- Only a shebang line and blank lines may precede the header; any code before it hides it
- A Python docstring counts bare or with an `r`/`R` prefix; a bytes or f-string is no header

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imports

- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](../notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](../notes/interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/kept-snapshot.ts`](../notes/kept-snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](../notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_LINE_CHARS`](#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:17` |
| [`isMissingFileError`](#interface-isMissingFileError) | function | ×3 | ×4 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:152-154` |
| [`paragraphLine`](#interface-paragraphLine) | function | ×2 | ×2 | The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:109-117` |
| [`HEADER_READ_BYTES`](#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | A header comment cut off by this limit has no closing mark and counts as none. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:16` |
| [`fileHead`](#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives… | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:147-149` |
| [`headerComment`](#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:130-138` |
| [`headerLine`](#interface-headerLine) | function | ×1 | ×1 | The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:141-144` |
| [`readHeadersAt`](#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:162-174` |

<a id="interface-MAX_LINE_CHARS"></a>

**`MAX_LINE_CHARS`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:17` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

<a id="interface-isMissingFileError"></a>

**`isMissingFileError`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:152-154` · function · ×3 files · ×4 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

<a id="interface-paragraphLine"></a>

**`paragraphLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:109-117` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS.

<a id="interface-HEADER_READ_BYTES"></a>

**`HEADER_READ_BYTES`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:16` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

A header comment cut off by this limit has no closing mark and counts as none.

<a id="interface-fileHead"></a>

**`fileHead`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:147-149` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives them.

<a id="interface-headerComment"></a>

**`headerComment`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:130-138` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

<a id="interface-headerLine"></a>

**`headerLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:141-144` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`.

<a id="interface-readHeadersAt"></a>

**`readHeadersAt`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:162-174` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.
