# `packages/agent-catalogues/src/marketplaces.ts`

The agent and skill catalogues read from marketplace repositories on GitHub. `load` delivers the content as the…

## Directory

- [`packages/agent-catalogues/src/`](../src.md)

## Imports

- [`packages/agent-catalogues/src/marketplaces/download.ts`](marketplaces/download.ts.md)
- [`packages/agent-catalogues/src/marketplaces/marketplace.ts`](marketplaces/marketplace.ts.md)
- [`packages/agent-catalogues/src/marketplaces/repositoryCache.ts`](marketplaces/repositoryCache.ts.md)
- [`packages/agent-catalogues/src/types.ts`](types.ts.md)

## Imported by

- [`packages/agent-catalogues/src/index.ts`](index.ts.md)
- [`packages/agent-catalogues/src/mcpRegistry.ts`](mcpRegistry.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`marketplaceCatalogues`](#interface-marketplaceCatalogues) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/marketplaces.ts:27-32` |
| [`unlessAborted`](#interface-unlessAborted) | function | ×1 | ×1 | Lets one caller leave while the shared reading goes on for the others. | `packages/agent-catalogues/src/marketplaces.ts:83-94` |

<a id="interface-marketplaceCatalogues"></a>

**`marketplaceCatalogues`** · `packages/agent-catalogues/src/marketplaces.ts:27-32` · function · ×1 files · ×1 uses

```ts
export function marketplaceCatalogues(options: { cacheDirectory: string }): WholeCatalogue[]
```

<a id="interface-unlessAborted"></a>

**`unlessAborted`** · `packages/agent-catalogues/src/marketplaces.ts:83-94` · function · ×1 files · ×1 uses

```ts
export async function unlessAborted<Result>(work: Promise<Result>, signal: AbortSignal | undefined): Promise<Result>
```

Lets one caller leave while the shared reading goes on for the others.
