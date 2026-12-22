# `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`

The search palette's pure logic: ranking the search index's entries for a query and marking what matched.

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](palette.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreparedEntry`](#interface-PreparedEntry) | interface | ×1 | ×3 | An entry with what ranking compares, computed once per index. | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:41-52` |
| [`SearchResult`](#interface-SearchResult) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:30-38` |
| [`prepareSearch`](#interface-prepareSearch) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:79-81` |
| [`rankEntries`](#interface-rankEntries) | function | ×1 | ×1 | The entries matching every word of `query`, best first, at most `limit`; none for a query without words. | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:84-94` |
| [`resultRowHtml`](#interface-resultRowHtml) | function | ×1 | ×1 | One result row: state marker, path with its name emphasised, then the detail line; marks as `&lt;mark>`. `state` is null… | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:273-287` |
| [`MarkedText`](#interface-MarkedText) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:24-28` |
| [`TextRange`](#interface-TextRange) | interface | ×0 | ×0 | A half-open range of code units, `[start, end)`. | `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:19-22` |

<a id="interface-PreparedEntry"></a>

**`PreparedEntry`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:41-52` · interface · ×1 files · ×3 uses

```ts
export interface PreparedEntry
```

An entry with what ranking compares, computed once per index.

<a id="interface-SearchResult"></a>

**`SearchResult`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:30-38` · interface · ×1 files · ×1 uses

```ts
export interface SearchResult
```

<a id="interface-prepareSearch"></a>

**`prepareSearch`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:79-81` · function · ×1 files · ×2 uses

```ts
export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[]
```

<a id="interface-rankEntries"></a>

**`rankEntries`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:84-94` · function · ×1 files · ×1 uses

```ts
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[]
```

The entries matching every word of `query`, best first, at most `limit`; none for a query without words.

<a id="interface-resultRowHtml"></a>

**`resultRowHtml`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:273-287` · function · ×1 files · ×1 uses

```ts
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string
```

One result row: state marker, path with its name emphasised, then the detail line; marks as `<mark>`.
`state` is null for an id the graph does not hold (yet).

<a id="interface-MarkedText"></a>

**`MarkedText`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:24-28` · interface · ×0 files · ×0 uses

```ts
export interface MarkedText
```

<a id="interface-TextRange"></a>

**`TextRange`** · `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts:19-22` · interface · ×0 files · ×0 uses

```ts
export interface TextRange
```

A half-open range of code units, `[start, end)`.
