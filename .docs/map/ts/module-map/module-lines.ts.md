# `ts/module-map/module-lines.ts`

Reads the header comment at the top of a file and cuts it to the one summary line the module map shows.

Also the one home of the map's line cut length, which doubles as the limit of a note's summary.

Consumes:
- fileBytesAt (ts/git.ts)

Provides:
- headerComment, headerLine, paragraphLine, fileHead, readHeadersAt, isMissingFileError
- MAX_LINE_CHARS (120), HEADER_READ_BYTES (16384)

Invariants:
- A header is taken from the first 16,384 bytes only, so disk and commit reads agree; a comment cut by this limit counts as none
- A paragraph ends at a blank line or a list item; a text starting with a list item gives that item
- Lines over 120 characters are cut at a word boundary with a trailing ellipsis
- A file with unknown comment syntax has no header; a file without extension takes `#` comments

## Directory

- [`ts/module-map/`](../module-map.md)

## Imports

- [`ts/git.ts`](../git.ts.md)

## Imported by

- [`ts/notes/guidance.ts`](../notes/guidance.ts.md)
- [`ts/notes/interfaces.ts`](../notes/interfaces.ts.md)
- [`ts/notes/read.ts`](../notes/read.ts.md)
- [`ts/notes/write.ts`](../notes/write.ts.md)
- [`ts/pages/page.ts`](../pages/page.ts.md)
- [`ts/views/views.ts`](../views/views.ts.md)
- [`ts/visualize/graph.ts`](../visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_LINE_CHARS`](#interface-MAX_LINE_CHARS) | constant | ×3 | ×4 |  | `ts/module-map/module-lines.ts:17` |
| [`isMissingFileError`](#interface-isMissingFileError) | function | ×2 | ×5 | Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule). | `ts/module-map/module-lines.ts:150-152` |
| [`paragraphLine`](#interface-paragraphLine) | function | ×2 | ×2 | The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS. | `ts/module-map/module-lines.ts:107-115` |
| [`HEADER_READ_BYTES`](#interface-HEADER_READ_BYTES) | constant | ×1 | ×1 | A header comment cut off by this limit has no closing mark and counts as none. | `ts/module-map/module-lines.ts:16` |
| [`fileHead`](#interface-fileHead) | function | ×1 | ×1 | The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives… | `ts/module-map/module-lines.ts:145-147` |
| [`headerComment`](#interface-headerComment) | function | ×1 | ×1 | The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped. | `ts/module-map/module-lines.ts:128-136` |
| [`headerLine`](#interface-headerLine) | function | ×1 | ×1 | The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`. | `ts/module-map/module-lines.ts:139-142` |
| [`readHeadersAt`](#interface-readHeadersAt) | function | ×1 | ×1 | The header comment of every file among `files` that has one, from the content of `commit`. | `ts/module-map/module-lines.ts:160-172` |

<a id="interface-MAX_LINE_CHARS"></a>

**`MAX_LINE_CHARS`** · `ts/module-map/module-lines.ts:17` · constant · ×3 files · ×4 uses

```ts
export const MAX_LINE_CHARS
```

<a id="interface-isMissingFileError"></a>

**`isMissingFileError`** · `ts/module-map/module-lines.ts:150-152` · function · ×2 files · ×5 uses

```ts
export function isMissingFileError(error: unknown): boolean
```

Whether `error` says a file is missing on disk or is no regular file (a directory, a submodule).

<a id="interface-paragraphLine"></a>

**`paragraphLine`** · `ts/module-map/module-lines.ts:107-115` · function · ×2 files · ×2 uses

```ts
export function paragraphLine(text: string): string
```

The lines of the first paragraph of `text`, each trimmed, joined by one space and cut to MAX_LINE_CHARS.

<a id="interface-HEADER_READ_BYTES"></a>

**`HEADER_READ_BYTES`** · `ts/module-map/module-lines.ts:16` · constant · ×1 files · ×1 uses

```ts
export const HEADER_READ_BYTES
```

A header comment cut off by this limit has no closing mark and counts as none.

<a id="interface-fileHead"></a>

**`fileHead`** · `ts/module-map/module-lines.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function fileHead(bytes: Uint8Array): string
```

The text a header is taken from: the first HEADER_READ_BYTES bytes of a file's `bytes`, as reading them from disk gives them.

<a id="interface-headerComment"></a>

**`headerComment`** · `ts/module-map/module-lines.ts:128-136` · function · ×1 files · ×1 uses

```ts
export function headerComment(filePath: string, content: string): string | undefined
```

The whole text of the comment at the top of the file: its lines without comment markers, outer blank lines dropped.

<a id="interface-headerLine"></a>

**`headerLine`** · `ts/module-map/module-lines.ts:139-142` · function · ×1 files · ×1 uses

```ts
export function headerLine(filePath: string, content: string): string | undefined
```

The one line of the comment at the top of the file `filePath` with `content`: its `paragraphLine`.

<a id="interface-readHeadersAt"></a>

**`readHeadersAt`** · `ts/module-map/module-lines.ts:160-172` · function · ×1 files · ×1 uses

```ts
export async function readHeadersAt(
  repositoryDir: string,
  commit: string,
  files: readonly string[],
): Promise<Map<string, string>>
```

The header comment of every file among `files` that has one, from the content of `commit`.
