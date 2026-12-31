# `src/frontend/lib/repo-map/palette-lib.ts`

Ranks the search index's entries for a query and marks what matched. Every word of the query must match; a match in the…

## Directory

- [`src/frontend/lib/repo-map/`](../repo-map.md)

## Imports

- [`src/frontend/lib/repo-map/nodes.ts`](nodes.ts.md)
- [`src/frontend/lib/repo-map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](../../../../packages/memory-store/ts/repo_map/visualize/client/palette.ts.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreparedEntry`](#interface-PreparedEntry) | interface | ×2 | ×4 | An entry with what every query compares, so that it is computed once. | `src/frontend/lib/repo-map/palette-lib.ts:31-41` |
| [`prepareSearch`](#interface-prepareSearch) | function | ×2 | ×3 |  | `src/frontend/lib/repo-map/palette-lib.ts:67-69` |
| [`rankEntries`](#interface-rankEntries) | function | ×2 | ×2 | Best first; none for a query without words. | `src/frontend/lib/repo-map/palette-lib.ts:72-82` |
| [`SearchResult`](#interface-SearchResult) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/palette-lib.ts:20-28` |
| [`resultRowHtml`](#interface-resultRowHtml) | function | ×1 | ×1 | `state` is null for an id the graph does not hold. | `src/frontend/lib/repo-map/palette-lib.ts:243-257` |
| [`MarkedText`](#interface-MarkedText) | interface | ×0 | ×0 |  | `src/frontend/lib/repo-map/palette-lib.ts:14-18` |
| [`TextRange`](#interface-TextRange) | interface | ×0 | ×0 | Half-open, in code units. | `src/frontend/lib/repo-map/palette-lib.ts:9-12` |

<a id="interface-PreparedEntry"></a>

**`PreparedEntry`** · `src/frontend/lib/repo-map/palette-lib.ts:31-41` · interface · ×2 files · ×4 uses

```ts
export interface PreparedEntry
```

An entry with what every query compares, so that it is computed once.

<a id="interface-prepareSearch"></a>

**`prepareSearch`** · `src/frontend/lib/repo-map/palette-lib.ts:67-69` · function · ×2 files · ×3 uses

```ts
export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[]
```

<a id="interface-rankEntries"></a>

**`rankEntries`** · `src/frontend/lib/repo-map/palette-lib.ts:72-82` · function · ×2 files · ×2 uses

```ts
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[]
```

Best first; none for a query without words.

<a id="interface-SearchResult"></a>

**`SearchResult`** · `src/frontend/lib/repo-map/palette-lib.ts:20-28` · interface · ×1 files · ×1 uses

```ts
export interface SearchResult
```

<a id="interface-resultRowHtml"></a>

**`resultRowHtml`** · `src/frontend/lib/repo-map/palette-lib.ts:243-257` · function · ×1 files · ×1 uses

```ts
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string
```

`state` is null for an id the graph does not hold.

<a id="interface-MarkedText"></a>

**`MarkedText`** · `src/frontend/lib/repo-map/palette-lib.ts:14-18` · interface · ×0 files · ×0 uses

```ts
export interface MarkedText
```

<a id="interface-TextRange"></a>

**`TextRange`** · `src/frontend/lib/repo-map/palette-lib.ts:9-12` · interface · ×0 files · ×0 uses

```ts
export interface TextRange
```

Half-open, in code units.
