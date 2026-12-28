# `packages/agent-catalogues/src/marketplaces/marketplace.ts`

Reads a marketplace repository's plugin list into the agents and skills it offers, refusing unusable ones.

Consumes:
- A repository copy and its `.claude-plugin/marketplace.json`

Provides:
- Offers with a version each, and a reason per refused plugin

Invariants:
- A version hashes exactly what a download delivers: the folder's git tree, or commit and folder for another repository, plus the added manifest fields
- A plugin in another repository is described by its marketplace entry alone, because reading more would download it

## Directory

- [`packages/agent-catalogues/src/marketplaces/`](../marketplaces.md)

## Imports

- [`packages/agent-catalogues/src/marketplaces/git.ts`](git.ts.md)
- [`packages/agent-catalogues/src/marketplaces/repositoryCache.ts`](repositoryCache.ts.md)
- [`packages/agent-catalogues/src/types.ts`](../types.ts.md)

## Imported by

- [`packages/agent-catalogues/src/marketplaces.ts`](../marketplaces.ts.md)
- [`packages/agent-catalogues/src/marketplaces/download.ts`](download.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Manifest`](#interface-Manifest) | type | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:47` |
| [`MarketplaceReading`](#interface-MarketplaceReading) | type | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:61` |
| [`MarketplaceSource`](#interface-MarketplaceSource) | type | ×1 | ×3 | `repository`: owner and name on GitHub; `id`: of the catalogues made from it. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:64` |
| [`Offer`](#interface-Offer) | type | ×1 | ×1 | `manifest`: the fields the marketplace adds to a plugin's own; null for a skill. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:56` |
| [`Offers`](#interface-Offers) | type | ×1 | ×1 | Both by entry; a refusal is a sentence for the owner. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:59` |
| [`PLUGIN_MANIFEST`](#interface-PLUGIN_MANIFEST) | constant | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:17` |
| [`Place`](#interface-Place) | type | ×1 | ×1 | A folder of `repository` at `commit`; `""` is the repository itself. `tree`: its git tree in the marketplace's own… | `packages/agent-catalogues/src/marketplaces/marketplace.ts:53` |
| [`githubAddress`](#interface-githubAddress) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:145-147` |
| [`isPlainObject`](#interface-isPlainObject) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:97-99` |
| [`mergedManifest`](#interface-mergedManifest) | function | ×1 | ×1 | The plugin.json to deliver. `own`: the one in the plugin's folder, empty without one. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:102-107` |
| [`readMarketplace`](#interface-readMarketplace) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:78-95` |

<a id="interface-Manifest"></a>

**`Manifest`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:47` · type · ×1 files · ×2 uses

```ts
export type Manifest
```

<a id="interface-MarketplaceReading"></a>

**`MarketplaceReading`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:61` · type · ×1 files · ×2 uses

```ts
export type MarketplaceReading
```

<a id="interface-MarketplaceSource"></a>

**`MarketplaceSource`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:64` · type · ×1 files · ×3 uses

```ts
export type MarketplaceSource
```

`repository`: owner and name on GitHub; `id`: of the catalogues made from it.

<a id="interface-Offer"></a>

**`Offer`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:56` · type · ×1 files · ×1 uses

```ts
export type Offer
```

`manifest`: the fields the marketplace adds to a plugin's own; null for a skill.

<a id="interface-Offers"></a>

**`Offers`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:59` · type · ×1 files · ×1 uses

```ts
export type Offers
```

Both by entry; a refusal is a sentence for the owner.

<a id="interface-PLUGIN_MANIFEST"></a>

**`PLUGIN_MANIFEST`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:17` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_MANIFEST
```

<a id="interface-Place"></a>

**`Place`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:53` · type · ×1 files · ×1 uses

```ts
export type Place
```

A folder of `repository` at `commit`; `""` is the repository itself. `tree`: its git tree in the marketplace's own copy,
null when it lies in another repository, which is not downloaded yet.

<a id="interface-githubAddress"></a>

**`githubAddress`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:145-147` · function · ×1 files · ×1 uses

```ts
export function githubAddress(repository: string): string
```

<a id="interface-isPlainObject"></a>

**`isPlainObject`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function isPlainObject(value: unknown): value is Record<string, unknown>
```

<a id="interface-mergedManifest"></a>

**`mergedManifest`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:102-107` · function · ×1 files · ×1 uses

```ts
export function mergedManifest(own: Manifest, added: Manifest): Manifest
```

The plugin.json to deliver. `own`: the one in the plugin's folder, empty without one.

<a id="interface-readMarketplace"></a>

**`readMarketplace`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:78-95` · function · ×1 files · ×1 uses

```ts
export async function readMarketplace(source: MarketplaceSource, snapshot: Snapshot): Promise<MarketplaceReading>
```
