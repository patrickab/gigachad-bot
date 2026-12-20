# `src/tools/toolServer.ts`

Creates the tool server (contract `tool-server`): one loopback HTTP server that is the MCP server of every thread.

## Directory

- [`src/tools/`](../tools.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/tools/mcp.ts`](mcp.ts.md)
- [`src/tools/sessionEvents.ts`](sessionEvents.ts.md)
- [`src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`src/tools/types.ts`](types.ts.md)

## Imported by

- [`src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createToolServer`](#interface-createToolServer) | function | ×0 | ×0 |  | `src/tools/toolServer.ts:21-124` |

<a id="interface-createToolServer"></a>

**`createToolServer`** · `src/tools/toolServer.ts:21-124` · function · ×0 files · ×0 uses

```ts
export async function createToolServer(options: ToolServerOptions): Promise<ToolServer>
```
