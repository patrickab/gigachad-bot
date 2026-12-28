# `genai-host/src/library.ts`

Serves the store over HTTP: searches, installs and removes agents, skills and connectors.

Consumes:
- The `agent-catalogues` package's sources
- harness-bridge's library of installed items

Provides:
- GET /library/items (paged, with search), GET /library/item, POST /library/install, POST /library/connectors (add by address), DELETE /library/items/{installedId}

Invariants:
- An installed item stays listed whatever its catalogue does
- A list fails on its sources only when it has nothing to show, otherwise it answers with a notice
- A download is released however the request ends
- A client that goes away ends a read, never an install

Facts:
- server.ts puts all the routes behind the full token; they keep no state of their own
- A searched catalogue is asked with the query per request; otherwise all entries of the whole catalogues are read, matched and paged per request

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/answer-schemas.ts`](answer-schemas.ts.md)
- [`genai-host/src/json.ts`](json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LibraryRoutes`](#interface-LibraryRoutes) | type | ×1 | ×1 |  | `genai-host/src/library.ts:43-46` |
| [`createLibraryRoutes`](#interface-createLibraryRoutes) | function | ×1 | ×1 |  | `genai-host/src/library.ts:57-250` |
| [`LibraryRoutesOptions`](#interface-LibraryRoutesOptions) | type | ×0 | ×0 |  | `genai-host/src/library.ts:37-41` |
| [`StoreItem`](#interface-StoreItem) | type | ×0 | ×0 |  | `genai-host/src/library.ts:33` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | type | ×0 | ×0 |  | `genai-host/src/library.ts:34` |
| [`StoreItemPage`](#interface-StoreItemPage) | type | ×0 | ×0 |  | `genai-host/src/library.ts:35` |

<a id="interface-LibraryRoutes"></a>

**`LibraryRoutes`** · `genai-host/src/library.ts:43-46` · type · ×1 files · ×1 uses

```ts
export type LibraryRoutes
```

<a id="interface-createLibraryRoutes"></a>

**`createLibraryRoutes`** · `genai-host/src/library.ts:57-250` · function · ×1 files · ×1 uses

```ts
export function createLibraryRoutes({ library, catalogues, ownAgents }: LibraryRoutesOptions): LibraryRoutes
```

<a id="interface-LibraryRoutesOptions"></a>

**`LibraryRoutesOptions`** · `genai-host/src/library.ts:37-41` · type · ×0 files · ×0 uses

```ts
export type LibraryRoutesOptions
```

<a id="interface-StoreItem"></a>

**`StoreItem`** · `genai-host/src/library.ts:33` · type · ×0 files · ×0 uses

```ts
export type StoreItem
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `genai-host/src/library.ts:34` · type · ×0 files · ×0 uses

```ts
export type StoreItemDetail
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `genai-host/src/library.ts:35` · type · ×0 files · ×0 uses

```ts
export type StoreItemPage
```
