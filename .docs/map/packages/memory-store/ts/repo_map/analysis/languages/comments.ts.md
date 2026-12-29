# `packages/memory-store/ts/repo_map/analysis/languages/comments.ts`

Turns doc comments into plain documentation text, with the line trimming that other comment readers share.

Languages that document with a `/** */` block or a run of marked line comments name their markers and get their documentation function here. The removal of shared indentation and outer blank lines is also used by the Python docstring reader and by the reader of a file's header comment for the map.

Consumes:
- The comments directly above a definition, in file order

Provides:
- Text without comment markers, shared indentation and outer blank lines; empty for a comment that is no documentation
- The same dedenting and blank-line trimming for lines of text from elsewhere

Facts:
- The last comment decides: a doc block directly above wins alone, else only the trailing run of marked lines counts
- The parse cache keys extractions by a hash of the sources under `analysis/`, so a change to the extracted text needs no version number

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](rust.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](typescript.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../../module-map/module-lines.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentDocumentation`](#interface-commentDocumentation) | function | ×2 | ×2 | Reads a `/**` block if the last comment is one, else the trailing run of line comments starting with a marker. | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:8-23` |
| [`dedentedLines`](#interface-dedentedLines) | function | ×2 | ×2 | `lines` without trailing whitespace and without the indentation its non-blank lines share. | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:33-38` |
| [`textWithoutOuterBlankLines`](#interface-textWithoutOuterBlankLines) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:40-42` |

<a id="interface-commentDocumentation"></a>

**`commentDocumentation`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:8-23` · function · ×2 files · ×2 uses

```ts
export function commentDocumentation(lineMarkers: readonly string[]): (commentTexts: readonly string[]) => string
```

Reads a `/**` block if the last comment is one, else the trailing run of line comments starting with a marker.

@param lineMarkers e.g. "//"

<a id="interface-dedentedLines"></a>

**`dedentedLines`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:33-38` · function · ×2 files · ×2 uses

```ts
export function dedentedLines(lines: readonly string[]): string[]
```

`lines` without trailing whitespace and without the indentation its non-blank lines share.

<a id="interface-textWithoutOuterBlankLines"></a>

**`textWithoutOuterBlankLines`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:40-42` · function · ×2 files · ×2 uses

```ts
export function textWithoutOuterBlankLines(lines: readonly string[]): string
```
