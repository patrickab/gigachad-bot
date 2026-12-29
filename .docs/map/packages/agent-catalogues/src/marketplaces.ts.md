# `packages/agent-catalogues/src/marketplaces.ts`

Turns a fixed list of GitHub marketplace repositories into the store's catalogues of agents and skills.

Consumes:
- The repository cache for a current copy of each marketplace, the marketplace reader for what it offers and the download for an entry's content
- harness-bridge's `EngineError` codes for failures

Provides:
- One catalogue per marketplace and offered kind, from four repositories of Anthropic and wshobson
- `load` of a refused entry fails with `invalid_input` and the refusal's reason, of an unknown one with `not_found`
- A way for one caller to abort its wait while the shared work goes on, also used by the MCP registry catalogue

Invariants:
- A marketplace's `id` names its cache folder and is the catalogue of installed items' origin

State:
- In memory, per marketplace: the reading of the last seen commit, shared by its agent and skill catalogues

Facts:
- A marketplace is read anew only when its repository's commit changed; a failed reading is dropped, so the next call reads again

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
