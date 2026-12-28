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

- [`packages/memory-store/ts/repo_map/file-reads.ts`](../file-reads.ts.md)
- [`packages/memory-store/ts/repo_map/notes/guidance.ts`](../notes/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](../notes/interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/write.ts`](../notes/write.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](../pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_LINE_CHARS`](#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 | The longest line the map shows, also the limit of a summary. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:10` |
| [`isMissingFileError`](#interface-isMissingFileError) | function | ×2 | ×2 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:145-147` |
| [`paragraphLine`](#interface-paragraphLine) | function | ×2 | ×2 | The first paragraph of `text` as one line, cut to MAX_LINE_CHARS; it ends before a blank line or a list item. A text… | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:102-110` |
| [`HEADER_READ_BYTES`](#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | The bytes of a file a header is looked for in; a header block that goes on beyond them counts as none. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:8` |
| [`fileHead`](#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:140-142` |
| [`headerComment`](#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:123-131` |
| [`headerLine`](#interface-headerLine) | function | ×1 | ×1 | The first paragraph of the file's header comment as one line. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:134-137` |
| [`readHeadersAt`](#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `packages/memory-store/ts/repo_map/module-map/module-lines.ts:154-166` |

<a id="interface-MAX_LINE_CHARS"></a>

**`MAX_LINE_CHARS`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:10` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

The longest line the map shows, also the limit of a summary.

<a id="interface-isMissingFileError"></a>

**`isMissingFileError`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:145-147` · function · ×2 files · ×2 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

<a id="interface-paragraphLine"></a>

**`paragraphLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:102-110` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The first paragraph of `text` as one line, cut to MAX_LINE_CHARS; it ends before a blank line or a list item. A text starting with a list item gives that item's first line.

<a id="interface-HEADER_READ_BYTES"></a>

**`HEADER_READ_BYTES`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:8` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

The bytes of a file a header is looked for in; a header block that goes on beyond them counts as none.

<a id="interface-fileHead"></a>

**`fileHead`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from.

<a id="interface-headerComment"></a>

**`headerComment`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:123-131` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

<a id="interface-headerLine"></a>

**`headerLine`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:134-137` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The first paragraph of the file's header comment as one line.

<a id="interface-readHeadersAt"></a>

**`readHeadersAt`** · `packages/memory-store/ts/repo_map/module-map/module-lines.ts:154-166` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.
