# `packages/agent-catalogues/src/types.ts`

Public types of agent-catalogues: what a source of the store offers (`CatalogueEntry`), the content it delivers for…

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
| [`CatalogueEntry`](#interface-CatalogueEntry) | type | ×3 | ×11 |  | `packages/agent-catalogues/src/types.ts:6-18` |
| [`LoadedContent`](#interface-LoadedContent) | type | ×2 | ×2 | Content ready for the library's `preview` and `install`. The caller calls `release` once done with it, which deletes… | `packages/agent-catalogues/src/types.ts:21` |
| [`WholeCatalogue`](#interface-WholeCatalogue) | type | ×2 | ×3 | Hand-picked or maintained sources, small enough to be read as a whole. | `packages/agent-catalogues/src/types.ts:38` |
| [`Catalogue`](#interface-Catalogue) | type | ×1 | ×1 |  | `packages/agent-catalogues/src/types.ts:49` |
| [`SearchedCatalogue`](#interface-SearchedCatalogue) | type | ×1 | ×1 | Too large to be read as a whole; only its own search reaches it. `cursor` is opaque. | `packages/agent-catalogues/src/types.ts:41-47` |

<a id="interface-CatalogueEntry"></a>

**`CatalogueEntry`** · `packages/agent-catalogues/src/types.ts:6-18` · type · ×3 files · ×11 uses

```ts
export type CatalogueEntry
```

<a id="interface-LoadedContent"></a>

**`LoadedContent`** · `packages/agent-catalogues/src/types.ts:21` · type · ×2 files · ×2 uses

```ts
export type LoadedContent
```

Content ready for the library's `preview` and `install`. The caller calls `release` once done with it, which deletes the download.

<a id="interface-WholeCatalogue"></a>

**`WholeCatalogue`** · `packages/agent-catalogues/src/types.ts:38` · type · ×2 files · ×3 uses

```ts
export type WholeCatalogue
```

Hand-picked or maintained sources, small enough to be read as a whole.

<a id="interface-Catalogue"></a>

**`Catalogue`** · `packages/agent-catalogues/src/types.ts:49` · type · ×1 files · ×1 uses

```ts
export type Catalogue
```

<a id="interface-SearchedCatalogue"></a>

**`SearchedCatalogue`** · `packages/agent-catalogues/src/types.ts:41-47` · type · ×1 files · ×1 uses

```ts
export type SearchedCatalogue
```

Too large to be read as a whole; only its own search reaches it. `cursor` is opaque.
