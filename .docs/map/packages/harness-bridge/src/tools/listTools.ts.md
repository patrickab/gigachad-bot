# `packages/harness-bridge/src/tools/listTools.ts`

Lists the tools an HTTP MCP server offers, with the size of each tool's definition in characters.

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imported by

- [`packages/harness-bridge/src/contextBreakdown.ts`](../contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](../t3/contextBreakdown.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`McpToolSize`](#interface-McpToolSize) | type | ×2 | ×2 | A tool's name as the server lists it and the characters of its definition (name, description, input schema). | `packages/harness-bridge/src/tools/listTools.ts:10` |
| [`listMcpToolSizes`](#interface-listMcpToolSizes) | function | ×0 | ×0 |  | `packages/harness-bridge/src/tools/listTools.ts:17-28` |

<a id="interface-McpToolSize"></a>

**`McpToolSize`** · `packages/harness-bridge/src/tools/listTools.ts:10` · type · ×2 files · ×2 uses

```ts
export type McpToolSize
```

A tool's name as the server lists it and the characters of its definition (name, description, input schema).

<a id="interface-listMcpToolSizes"></a>

**`listMcpToolSizes`** · `packages/harness-bridge/src/tools/listTools.ts:17-28` · function · ×0 files · ×0 uses

```ts
export function listMcpToolSizes(server: { url: string; headers?: Record<string, string> }): Promise<McpToolSize[] | null>
```
