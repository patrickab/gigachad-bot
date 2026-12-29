# `packages/agent-catalogues/src/index.ts`

Entry of agent-catalogues: opens every source of agents, skills and connectors that the app's store offers.
Entry: Library entry of agent-catalogues: the store's sources are opened here

Consumes:
- The three kinds of source: GitHub marketplaces, the hand-picked vendor connectors and the MCP registry

Provides:
- One ordered list of catalogues (marketplaces, then hand-picked, then registry), without reading a remote source until it is asked
- The default cache folder `~/.cache/gigachad/catalogues`, which the caller can replace
- The package's public types

Facts:
- A hand-picked connector definition that harness-bridge refuses makes opening the catalogues throw

## Directory

- [`packages/agent-catalogues/src/`](../src.md)

## Imports

- [`packages/agent-catalogues/src/marketplaces.ts`](marketplaces.ts.md)
- [`packages/agent-catalogues/src/mcpRegistry.ts`](mcpRegistry.ts.md)
- [`packages/agent-catalogues/src/types.ts`](types.ts.md)
- [`packages/agent-catalogues/src/vendorConnectors.ts`](vendorConnectors.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openCatalogues`](#interface-openCatalogues) | function | ×0 | ×0 | Every source of the store; none is read until asked. `cacheDirectory` defaults to `~/.cache/gigachad/catalogues`. | `packages/agent-catalogues/src/index.ts:13-16` |

<a id="interface-openCatalogues"></a>

**`openCatalogues`** · `packages/agent-catalogues/src/index.ts:13-16` · function · ×0 files · ×0 uses

```ts
export function openCatalogues(options: { cacheDirectory?: string } = {}): readonly Catalogue[]
```

Every source of the store; none is read until asked. `cacheDirectory` defaults to `~/.cache/gigachad/catalogues`.
