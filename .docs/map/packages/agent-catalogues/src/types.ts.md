# `packages/agent-catalogues/src/types.ts`

Defines what a source of the store is: the entries it offers and the content it delivers for installing.

Consumes:
- harness-bridge's library types for item kinds, origins and installable content

Provides:
- Two catalogue forms: one read as a whole and one reached only by its own search with an opaque cursor
- The failure codes of `load`: `not_found`, `invalid_input` with a reason for the owner, `unavailable` when the source does not answer

Invariants:
- An entry's origin keeps the same `catalogue` and `entry` over versions
- The caller of `load` calls `release` when done, which deletes the download

Facts:
- The two catalogue forms are told apart by `"entries" in catalogue`

## Directory

- [`packages/agent-catalogues/src/`](../src.md)

## Imported by

- [`packages/agent-catalogues/src/index.ts`](index.ts.md)
- [`packages/agent-catalogues/src/marketplaces.ts`](marketplaces.ts.md)
- [`packages/agent-catalogues/src/marketplaces/download.ts`](marketplaces/download.ts.md)
- [`packages/agent-catalogues/src/marketplaces/marketplace.ts`](marketplaces/marketplace.ts.md)
- [`packages/agent-catalogues/src/mcpRegistry.ts`](mcpRegistry.ts.md)
- [`packages/agent-catalogues/src/vendorConnectors.ts`](vendorConnectors.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CatalogueEntry`](#interface-CatalogueEntry) | type | ×3 | ×11 |  | `packages/agent-catalogues/src/types.ts:5-16` |
| [`LoadedContent`](#interface-LoadedContent) | type | ×2 | ×2 | Content for the library's `preview` and `install`. The caller calls `release` when done, which deletes the download. | `packages/agent-catalogues/src/types.ts:19` |
| [`WholeCatalogue`](#interface-WholeCatalogue) | type | ×2 | ×3 | A source small enough to be read as a whole. | `packages/agent-catalogues/src/types.ts:36` |
| [`Catalogue`](#interface-Catalogue) | type | ×1 | ×1 |  | `packages/agent-catalogues/src/types.ts:47` |
| [`SearchedCatalogue`](#interface-SearchedCatalogue) | type | ×1 | ×1 | A source that only its own search reaches. `cursor` is opaque. | `packages/agent-catalogues/src/types.ts:39-45` |

<a id="interface-CatalogueEntry"></a>

**`CatalogueEntry`** · `packages/agent-catalogues/src/types.ts:5-16` · type · ×3 files · ×11 uses

```ts
export type CatalogueEntry
```

<a id="interface-LoadedContent"></a>

**`LoadedContent`** · `packages/agent-catalogues/src/types.ts:19` · type · ×2 files · ×2 uses

```ts
export type LoadedContent
```

Content for the library's `preview` and `install`. The caller calls `release` when done, which deletes the download.

<a id="interface-WholeCatalogue"></a>

**`WholeCatalogue`** · `packages/agent-catalogues/src/types.ts:36` · type · ×2 files · ×3 uses

```ts
export type WholeCatalogue
```

A source small enough to be read as a whole.

<a id="interface-Catalogue"></a>

**`Catalogue`** · `packages/agent-catalogues/src/types.ts:47` · type · ×1 files · ×1 uses

```ts
export type Catalogue
```

<a id="interface-SearchedCatalogue"></a>

**`SearchedCatalogue`** · `packages/agent-catalogues/src/types.ts:39-45` · type · ×1 files · ×1 uses

```ts
export type SearchedCatalogue
```

A source that only its own search reaches. `cursor` is opaque.
