# `packages/memory-store/ts/repo_map/analysis/languages/comments.ts`

Turns the doc comments directly above a definition into plain documentation text.

A shared helper for languages that document with a `/** */` block or a run of marked line comments; a language names its markers and gets its documentation function.

Consumes:
- The comments directly above a definition, in file order

Provides:
- Text without comment markers, shared indentation and outer blank lines; empty for a comment that is no documentation

Facts:
- The last comment decides: a doc block directly above wins alone, else only the trailing run of marked lines counts
- The Rust and TypeScript units use it, so a change to the extracted text needs a VERSION bump in both, else their parse cache serves old results

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](rust.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](typescript.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentDocumentation`](#interface-commentDocumentation) | function | ×2 | ×2 | Reads a `/**` block if the last comment is one, else the trailing run of line comments starting with a marker. | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:8-23` |

<a id="interface-commentDocumentation"></a>

**`commentDocumentation`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:8-23` · function · ×2 files · ×2 uses

```ts
export function commentDocumentation(lineMarkers: readonly string[]): (commentTexts: readonly string[]) => string
```

Reads a `/**` block if the last comment is one, else the trailing run of line comments starting with a marker.

@param lineMarkers e.g. "//"
