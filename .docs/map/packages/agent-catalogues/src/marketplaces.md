# `packages/agent-catalogues/src/marketplaces`

Reads plugin marketplaces on GitHub and fetches the agents and skills they offer, distrusting their content.

A marketplace is a repository whose `.claude-plugin/marketplace.json` lists plugins; this is how agents and skills published by strangers reach the library, the owner's store of installed ones. A local copy of the repository, shared by the processes that use one cache folder, is refreshed at most once an hour (`repositoryCache.ts`), and the last copy serves on while the repository does not answer. `marketplace.ts` reads that copy into offers, each with a version, and a reason for each refused plugin. `download.ts` then puts one offer into a temp folder for the library, fetching from the plugin's own repository where it has one, and refuses it whole when a link points outside its content.

## Boundaries

- Git runs on these repositories cut off from the user's and machine's settings and limited to https (`git.ts`; `marketplace.ts` checks each address before git sees it)

## Where to change

- Support more of the marketplace format, or change which plugins are refused: `packages/agent-catalogues/src/marketplaces/download.ts`, `packages/agent-catalogues/src/marketplaces/marketplace.ts`
- Change how often a repository is asked anew or how long old copies are kept: `packages/agent-catalogues/src/marketplaces/repositoryCache.ts`

## Parent

- [`packages/agent-catalogues/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`download.ts`](marketplaces/download.ts.md)               | Puts an offered agent or skill into a temp folder for the library, refusing what is incomplete or unsafe. |
| [`git.ts`](marketplaces/git.ts.md)                         | Runs git on repositories of strangers, cut off from the user's and machine's settings and limited to https. |
| [`marketplace.ts`](marketplaces/marketplace.ts.md)         | Reads a marketplace repository's plugin list into the agents and skills it offers, refusing unusable ones. |
| [`repositoryCache.ts`](marketplaces/repositoryCache.ts.md) | Keeps a local copy of a GitHub repository's present state, shared by all processes using one cache folder. |

## Imports from

- [`packages/agent-catalogues/src/`](../src.md)

## Imported by

- [`packages/agent-catalogues/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarketplaceReading`](marketplaces/marketplace.ts.md#interface-MarketplaceReading) | type | ×1 | ×2 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:51` |
| [`MarketplaceSource`](marketplaces/marketplace.ts.md#interface-MarketplaceSource) | type | ×1 | ×3 | `repository` is `owner/name` on GitHub. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:54` |
| [`Offers`](marketplaces/marketplace.ts.md#interface-Offers) | type | ×1 | ×1 | Both keyed by entry; a refusal is a sentence for the owner. | `packages/agent-catalogues/src/marketplaces/marketplace.ts:49` |
| [`Snapshot`](marketplaces/repositoryCache.ts.md#interface-Snapshot) | type | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:17` |
| [`download`](marketplaces/download.ts.md#interface-download) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/download.ts:14-34` |
| [`githubAddress`](marketplaces/marketplace.ts.md#interface-githubAddress) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:133-135` |
| [`readMarketplace`](marketplaces/marketplace.ts.md#interface-readMarketplace) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/marketplace.ts:68-85` |
| [`repositoryCache`](marketplaces/repositoryCache.ts.md#interface-repositoryCache) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:24-88` |

**`MarketplaceReading`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:51` · type · ×1 files · ×2 uses

```ts
export type MarketplaceReading
```

**`MarketplaceSource`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:54` · type · ×1 files · ×3 uses

```ts
export type MarketplaceSource
```

`repository` is `owner/name` on GitHub.

**`Offers`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:49` · type · ×1 files · ×1 uses

```ts
export type Offers
```

Both keyed by entry; a refusal is a sentence for the owner.

**`Snapshot`** · `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:17` · type · ×1 files · ×1 uses

```ts
export type Snapshot
```

**`download`** · `packages/agent-catalogues/src/marketplaces/download.ts:14-34` · function · ×1 files · ×1 uses

```ts
export async function download(offer: Offer, marketplaceCopy: string, signal?: AbortSignal): Promise<LoadedContent>
```

**`githubAddress`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:133-135` · function · ×1 files · ×1 uses

```ts
export function githubAddress(repository: string): string
```

**`readMarketplace`** · `packages/agent-catalogues/src/marketplaces/marketplace.ts:68-85` · function · ×1 files · ×1 uses

```ts
export async function readMarketplace(source: MarketplaceSource, snapshot: Snapshot): Promise<MarketplaceReading>
```

**`repositoryCache`** · `packages/agent-catalogues/src/marketplaces/repositoryCache.ts:24-88` · function · ×1 files · ×1 uses

```ts
export function repositoryCache({ url, directory }: { url: string; directory: string }): RepositoryCache
```
