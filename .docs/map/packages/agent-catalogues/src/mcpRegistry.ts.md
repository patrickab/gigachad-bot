# `packages/agent-catalogues/src/mcpRegistry.ts`

The searched catalogue of the connectors in the MCP registry (registry.modelcontextprotocol.io, API v0.1).

## Directory

- [`packages/agent-catalogues/src/`](../src.md)

## Imports

- [`packages/agent-catalogues/src/marketplaces.ts`](marketplaces.ts.md)
- [`packages/agent-catalogues/src/types.ts`](types.ts.md)

## Imported by

- [`packages/agent-catalogues/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mcpRegistry`](#interface-mcpRegistry) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/mcpRegistry.ts:96-163` |

<a id="interface-mcpRegistry"></a>

**`mcpRegistry`** · `packages/agent-catalogues/src/mcpRegistry.ts:96-163` · function · ×1 files · ×1 uses

```ts
export function mcpRegistry({
  registryUrl = REGISTRY_URL,
  timeoutMilliseconds = ANSWER_TIMEOUT_MILLISECONDS,
} = {}): SearchedCatalogue
```
