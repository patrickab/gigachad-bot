# `packages/memory-store/ts/repo_map/analysis/languages/comments.ts`

Turns the doc comments directly above a definition into plain documentation text.

A shared helper for languages that document with a `/** */` block or a run of marked line comments; a language names its markers and gets its documentation function.

Consumes:
- The comments directly above a definition, in file order

Provides:
- Text without comment markers, shared indentation and outer blank lines; empty for a comment that is no documentation

Facts:
- The last comment decides: a doc block directly above wins alone, else only the trailing run of marked lines counts
- The Rust unit uses it; the TypeScript unit holds its own copy of the same rules, so a fix here does not reach it

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](rust.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentDocumentation`](#interface-commentDocumentation) | function | ×1 | ×1 | The documentation function of a unit whose line comments start with one of `lineMarkers` (e.g. "//", "#"). | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:12-27` |

<a id="interface-commentDocumentation"></a>

**`commentDocumentation`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:12-27` · function · ×1 files · ×1 uses

```ts
export function commentDocumentation(lineMarkers: readonly string[]): (commentTexts: readonly string[]) => string
```

The documentation function of a unit whose line comments start with one of `lineMarkers` (e.g. "//", "#").
