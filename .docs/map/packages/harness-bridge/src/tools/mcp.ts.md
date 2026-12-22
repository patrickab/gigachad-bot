# `packages/harness-bridge/src/tools/mcp.ts`

The MCP side of the tool server (contract `tool-server`, "/mcp"), on the official `@modelcontextprotocol/sdk`: one…

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FinishedCall`](#interface-FinishedCall) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:35-41` |
| [`McpServerSide`](#interface-McpServerSide) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:43-51` |
| [`handleMcpRequest`](#interface-handleMcpRequest) | function | ×1 | ×1 | Answers one `/mcp` request of an authenticated caller. | `packages/harness-bridge/src/tools/mcp.ts:56-65` |
| [`McpCaller`](#interface-McpCaller) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/mcp.ts:28-33` |

<a id="interface-FinishedCall"></a>

**`FinishedCall`** · `packages/harness-bridge/src/tools/mcp.ts:35-41` · type · ×1 files · ×1 uses

```ts
export type FinishedCall
```

<a id="interface-McpServerSide"></a>

**`McpServerSide`** · `packages/harness-bridge/src/tools/mcp.ts:43-51` · type · ×1 files · ×1 uses

```ts
export type McpServerSide
```

<a id="interface-handleMcpRequest"></a>

**`handleMcpRequest`** · `packages/harness-bridge/src/tools/mcp.ts:56-65` · function · ×1 files · ×1 uses

```ts
export async function handleMcpRequest(request: Request, caller: McpCaller, side: McpServerSide): Promise<Response>
```

Answers one `/mcp` request of an authenticated caller.

<a id="interface-McpCaller"></a>

**`McpCaller`** · `packages/harness-bridge/src/tools/mcp.ts:28-33` · type · ×0 files · ×0 uses

```ts
export type McpCaller
```
