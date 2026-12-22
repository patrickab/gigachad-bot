# `packages/memory-store/ts/repo_map/analysis/languages/comments.ts`

The documentation of units whose doc comment is a `/** … *\/` block or a run of line comments directly above a…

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
