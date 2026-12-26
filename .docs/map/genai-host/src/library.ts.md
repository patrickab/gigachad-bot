# `genai-host/src/library.ts`

The store over HTTP (contract library-http): one list of what can be installed and what is, joined from the catalogues,…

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
