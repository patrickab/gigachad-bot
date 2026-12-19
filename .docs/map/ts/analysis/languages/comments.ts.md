# `ts/analysis/languages/comments.ts`

Builds the documentation reader for languages whose doc comments are `/** */` blocks or runs of line comments.

Used by the Rust unit; the TypeScript unit has its own near-identical reader.

Provides:
- commentDocumentation(lineMarkers) -> function over the comment texts above a definition

Invariants:
- The last comment decides: a `/**` block alone, else the trailing run of comments starting with a line marker
- A plain `/*` block or any other comment gives ""
- Markers are stripped, shared indentation removed, outer blank lines dropped

## Directory

- [`ts/analysis/languages/`](../languages.md)

## Imported by

- [`ts/analysis/languages/rust.ts`](rust.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentDocumentation`](#interface-commentDocumentation) | function | ×1 | ×1 | The documentation function of a unit whose line comments start with one of `lineMarkers` (e.g. "//", "#"). | `ts/analysis/languages/comments.ts:12-27` |

<a id="interface-commentDocumentation"></a>

**`commentDocumentation`** · `ts/analysis/languages/comments.ts:12-27` · function · ×1 files · ×1 uses

```ts
export function commentDocumentation(lineMarkers: readonly string[]): (commentTexts: readonly string[]) => string
```

The documentation function of a unit whose line comments start with one of `lineMarkers` (e.g. "//", "#").
