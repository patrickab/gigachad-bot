# `packages/agent-catalogues/src/index.ts`

The entry of agent-catalogues: finds and downloads what the store offers, for genai-host to install into…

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
| [`openCatalogues`](#interface-openCatalogues) | function | ×0 | ×0 | Every source of the store. `cacheDirectory`: default `~/.cache/gigachad/catalogues`. Nothing is read until asked. | `packages/agent-catalogues/src/index.ts:14-17` |

<a id="interface-openCatalogues"></a>

**`openCatalogues`** · `packages/agent-catalogues/src/index.ts:14-17` · function · ×0 files · ×0 uses

```ts
export function openCatalogues(options: { cacheDirectory?: string } = {}): readonly Catalogue[]
```

Every source of the store. `cacheDirectory`: default `~/.cache/gigachad/catalogues`. Nothing is read until asked.
