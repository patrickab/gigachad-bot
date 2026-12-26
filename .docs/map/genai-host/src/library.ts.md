# `genai-host/src/library.ts`

Serves the store over HTTP: searches, installs and removes agents, skills and connectors.

Consumes:
- The `agent-catalogues` package's sources
- harness-bridge's library of installed items

Provides:
- Paged item lists with search, item details, install, add connector by address and delete

Invariants:
- An installed item stays listed whatever its catalogue does

Facts:
- A searched catalogue is asked with the query per request; otherwise all entries of the whole catalogues are read, matched and paged per request

## Directory

- [`genai-host/src/`](../src.md)

## Imports

- [`genai-host/src/json.ts`](json.ts.md)

## Imported by

- [`genai-host/src/server.ts`](server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LibraryRoutes`](#interface-LibraryRoutes) | type | ×1 | ×1 |  | `genai-host/src/library.ts:70-73` |
| [`createLibraryRoutes`](#interface-createLibraryRoutes) | function | ×1 | ×1 |  | `genai-host/src/library.ts:85-278` |
| [`LibraryRoutesOptions`](#interface-LibraryRoutesOptions) | type | ×0 | ×0 |  | `genai-host/src/library.ts:64-68` |
| [`StoreItem`](#interface-StoreItem) | type | ×0 | ×0 |  | `genai-host/src/library.ts:43-54` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | type | ×0 | ×0 |  | `genai-host/src/library.ts:56-60` |
| [`StoreItemPage`](#interface-StoreItemPage) | type | ×0 | ×0 |  | `genai-host/src/library.ts:62` |

<a id="interface-LibraryRoutes"></a>

**`LibraryRoutes`** · `genai-host/src/library.ts:70-73` · type · ×1 files · ×1 uses

```ts
export type LibraryRoutes
```

<a id="interface-createLibraryRoutes"></a>

**`createLibraryRoutes`** · `genai-host/src/library.ts:85-278` · function · ×1 files · ×1 uses

```ts
export function createLibraryRoutes({ library, catalogues, ownAgents }: LibraryRoutesOptions): LibraryRoutes
```

<a id="interface-LibraryRoutesOptions"></a>

**`LibraryRoutesOptions`** · `genai-host/src/library.ts:64-68` · type · ×0 files · ×0 uses

```ts
export type LibraryRoutesOptions
```

<a id="interface-StoreItem"></a>

**`StoreItem`** · `genai-host/src/library.ts:43-54` · type · ×0 files · ×0 uses

```ts
export type StoreItem
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `genai-host/src/library.ts:56-60` · type · ×0 files · ×0 uses

```ts
export type StoreItemDetail
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `genai-host/src/library.ts:62` · type · ×0 files · ×0 uses

```ts
export type StoreItemPage
```
