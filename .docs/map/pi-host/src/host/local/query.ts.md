# `pi-host/src/host/local/query.ts`

Session search scoring (M24): query compilation, weighted field scores and match spans for snippets.

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imported by

- [`pi-host/src/host/local/search.ts`](search.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONTENT_WEIGHT`](#interface-CONTENT_WEIGHT) | constant | ×1 | ×1 |  | `pi-host/src/host/local/query.ts:16` |
| [`CompiledSearchQuery`](#interface-CompiledSearchQuery) | type | ×1 | ×4 |  | `pi-host/src/host/local/query.ts:33-36` |
| [`SearchField`](#interface-SearchField) | type | ×1 | ×1 |  | `pi-host/src/host/local/query.ts:25-31` |
| [`TITLE_WEIGHT`](#interface-TITLE_WEIGHT) | constant | ×1 | ×1 | A session's name (`/name`) outranks transcript text. | `pi-host/src/host/local/query.ts:15` |
| [`compileSearchQuery`](#interface-compileSearchQuery) | function | ×1 | ×2 | Terms and phrases of `raw`, null when it has neither. | `pi-host/src/host/local/query.ts:86-114` |
| [`findSearchMatches`](#interface-findSearchMatches) | function | ×1 | ×3 | Every span of `text` the query matches, in text order and never overlapping: each quoted phrase verbatim, and each word… | `pi-host/src/host/local/query.ts:166-205` |
| [`scoreSearchFields`](#interface-scoreSearchFields) | function | ×1 | ×1 | Score of a document split into weighted fields, null when it does not match. | `pi-host/src/host/local/query.ts:127-160` |
| [`searchField`](#interface-searchField) | function | ×1 | ×2 |  | `pi-host/src/host/local/query.ts:45-48` |
| [`SearchMatchSpan`](#interface-SearchMatchSpan) | type | ×0 | ×0 |  | `pi-host/src/host/local/query.ts:38-43` |

<a id="interface-CONTENT_WEIGHT"></a>

**`CONTENT_WEIGHT`** · `pi-host/src/host/local/query.ts:16` · constant · ×1 files · ×1 uses

```ts
export const CONTENT_WEIGHT
```

<a id="interface-CompiledSearchQuery"></a>

**`CompiledSearchQuery`** · `pi-host/src/host/local/query.ts:33-36` · type · ×1 files · ×4 uses

```ts
export type CompiledSearchQuery
```

<a id="interface-SearchField"></a>

**`SearchField`** · `pi-host/src/host/local/query.ts:25-31` · type · ×1 files · ×1 uses

```ts
export type SearchField
```

<a id="interface-TITLE_WEIGHT"></a>

**`TITLE_WEIGHT`** · `pi-host/src/host/local/query.ts:15` · constant · ×1 files · ×1 uses

```ts
export const TITLE_WEIGHT
```

A session's name (`/name`) outranks transcript text.

<a id="interface-compileSearchQuery"></a>

**`compileSearchQuery`** · `pi-host/src/host/local/query.ts:86-114` · function · ×1 files · ×2 uses

```ts
export function compileSearchQuery(raw: string): CompiledSearchQuery | null
```

Terms and phrases of `raw`, null when it has neither.

<a id="interface-findSearchMatches"></a>

**`findSearchMatches`** · `pi-host/src/host/local/query.ts:166-205` · function · ×1 files · ×3 uses

```ts
export function findSearchMatches(text: string, query: CompiledSearchQuery): SearchMatchSpan[]
```

Every span of `text` the query matches, in text order and never overlapping: each quoted phrase verbatim, and
each word that matches a term, fuzzy hits included. Unlike `scoreSearchFields`, one matching term is enough.

<a id="interface-scoreSearchFields"></a>

**`scoreSearchFields`** · `pi-host/src/host/local/query.ts:127-160` · function · ×1 files · ×1 uses

```ts
export function scoreSearchFields(fields: SearchField[], query: CompiledSearchQuery): number | null
```

Score of a document split into weighted fields, null when it does not match.

<a id="interface-searchField"></a>

**`searchField`** · `pi-host/src/host/local/query.ts:45-48` · function · ×1 files · ×2 uses

```ts
export function searchField(text: string, weight: number): SearchField
```

<a id="interface-SearchMatchSpan"></a>

**`SearchMatchSpan`** · `pi-host/src/host/local/query.ts:38-43` · type · ×0 files · ×0 uses

```ts
export type SearchMatchSpan
```
