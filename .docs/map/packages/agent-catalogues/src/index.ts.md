# `packages/agent-catalogues/src/index.ts`

The entry of agent-catalogues: finds and downloads the agents, skills and connectors the store offers, ready to be…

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
