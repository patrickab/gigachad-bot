# `src/frontend/features/pi/searchMatch.ts`

Where a session search's query matches in a text: the browser's copy of pi-host's `findSearchMatches`…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/features/pi/useSearchHighlights.ts`](useSearchHighlights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`compileSearchQuery`](#interface-compileSearchQuery) | function | ×1 | ×1 | Terms and phrases of `raw`, null when it has neither. | `src/frontend/features/pi/searchMatch.ts:57-84` |
| [`findSearchMatches`](#interface-findSearchMatches) | function | ×1 | ×1 | Every span of `text` the query matches, in text order and never overlapping. | `src/frontend/features/pi/searchMatch.ts:87-123` |
| [`SearchQuery`](#interface-SearchQuery) | interface | ×0 | ×0 |  | `src/frontend/features/pi/searchMatch.ts:16-19` |
| [`SearchSpan`](#interface-SearchSpan) | interface | ×0 | ×0 |  | `src/frontend/features/pi/searchMatch.ts:21` |

<a id="interface-compileSearchQuery"></a>

**`compileSearchQuery`** · `src/frontend/features/pi/searchMatch.ts:57-84` · function · ×1 files · ×1 uses

```ts
export function compileSearchQuery(raw: string): SearchQuery | null
```

Terms and phrases of `raw`, null when it has neither.

<a id="interface-findSearchMatches"></a>

**`findSearchMatches`** · `src/frontend/features/pi/searchMatch.ts:87-123` · function · ×1 files · ×1 uses

```ts
export function findSearchMatches(text: string, query: SearchQuery): SearchSpan[]
```

Every span of `text` the query matches, in text order and never overlapping.

<a id="interface-SearchQuery"></a>

**`SearchQuery`** · `src/frontend/features/pi/searchMatch.ts:16-19` · interface · ×0 files · ×0 uses

```ts
export interface SearchQuery
```

<a id="interface-SearchSpan"></a>

**`SearchSpan`** · `src/frontend/features/pi/searchMatch.ts:21` · interface · ×0 files · ×0 uses

```ts
export interface SearchSpan
```
