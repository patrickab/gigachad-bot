# `packages/harness-bridge/src/tools/toolServer.ts`

Creates the tool server (contract `tool-server`): one loopback HTTP server that is the MCP server of every thread.

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](mcp.ts.md)
- [`packages/harness-bridge/src/tools/sessionEvents.ts`](sessionEvents.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createToolServer`](#interface-createToolServer) | function | ×0 | ×0 |  | `packages/harness-bridge/src/tools/toolServer.ts:26-155` |

<a id="interface-createToolServer"></a>

**`createToolServer`** · `packages/harness-bridge/src/tools/toolServer.ts:26-155` · function · ×0 files · ×0 uses

```ts
export async function createToolServer(options: ToolServerOptions): Promise<ToolServer>
```
