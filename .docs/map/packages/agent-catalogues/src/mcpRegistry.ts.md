# `packages/agent-catalogues/src/mcpRegistry.ts`

The searchable catalogue of connectors from the public MCP registry.

Consumes:
- The registry's HTTP API v0.1

Provides:
- Search, find and load of connectors; search also lists servers that load then refuses

Invariants:
- A connector holds at most one key
- Nothing from the registry may become an option or environment setting of `npx` or `uvx`

Facts:
- `find` repeats an answer, also a failure, for 5 minutes, because the store asks for each installed connector with every list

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
