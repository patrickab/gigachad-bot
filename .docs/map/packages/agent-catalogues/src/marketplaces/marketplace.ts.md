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
| [`Manifest`](#interface-Manifest) | type | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:40` |
| [`MarketplaceReading`](#interface-MarketplaceReading) | type | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:51` |
| [`MarketplaceSource`](#interface-MarketplaceSource) | type | ×1 | ×3 | `repository` is `owner/name` on GitHub. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:54` |
| [`Offer`](#interface-Offer) | type | ×1 | ×1 | `addedManifestFields` is null for a skill. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:46` |
| [`Offers`](#interface-Offers) | type | ×1 | ×1 | Both keyed by entry; a refusal is a sentence for the owner. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:49` |
| [`PLUGIN_MANIFEST`](#interface-PLUGIN_MANIFEST) | constant | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:10` |
| [`Place`](#interface-Place) | type | ×1 | ×1 | A folder of `repository` at `commit`, `""` for its root. `tree` is null when it lies in another repository. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:43` |
| [`githubAddress`](#interface-githubAddress) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:133-135` |
| [`isPlainObject`](#interface-isPlainObject) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:87-89` |
| [`mergedManifest`](#interface-mergedManifest) | function | ×1 | ×1 | The plugin.json to deliver: the marketplace's fields win over the plugin's own, but lists of content are joined. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:92-97` |
| [`readMarketplace`](#interface-readMarketplace) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:68-85` |

<a id="interface-Manifest"></a>

**`Manifest`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:40` · type · ×1 files · ×2 uses

```ts
export type Manifest
```

<a id="interface-MarketplaceReading"></a>

**`MarketplaceReading`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:51` · type · ×1 files · ×2 uses

```ts
export type MarketplaceReading
```

<a id="interface-MarketplaceSource"></a>

**`MarketplaceSource`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:54` · type · ×1 files · ×3 uses

```ts
export type MarketplaceSource
```

`repository` is `owner/name` on GitHub.

<a id="interface-Offer"></a>

**`Offer`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:46` · type · ×1 files · ×1 uses

```ts
export type Offer
```

`addedManifestFields` is null for a skill.

<a id="interface-Offers"></a>

**`Offers`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:49` · type · ×1 files · ×1 uses

```ts
export type Offers
```

Both keyed by entry; a refusal is a sentence for the owner.

<a id="interface-PLUGIN_MANIFEST"></a>

**`PLUGIN_MANIFEST`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:10` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_MANIFEST
```

<a id="interface-Place"></a>

**`Place`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:43` · type · ×1 files · ×1 uses

```ts
export type Place
```

A folder of `repository` at `commit`, `""` for its root. `tree` is null when it lies in another repository.

<a id="interface-githubAddress"></a>

**`githubAddress`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:133-135` · function · ×1 files · ×1 uses

```ts
export function githubAddress(repository: string): string
```

<a id="interface-isPlainObject"></a>

**`isPlainObject`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function isPlainObject(value: unknown): value is Record<string, unknown>
```

<a id="interface-mergedManifest"></a>

**`mergedManifest`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:92-97` · function · ×1 files · ×1 uses

```ts
export function mergedManifest(ownManifest: Manifest, addedFields: Manifest): Manifest
```

The plugin.json to deliver: the marketplace's fields win over the plugin's own, but lists of content are joined.

<a id="interface-readMarketplace"></a>

**`readMarketplace`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:68-85` · function · ×1 files · ×1 uses

```ts
export async function readMarketplace(source: MarketplaceSource, snapshot: Snapshot): Promise<MarketplaceReading>
```
