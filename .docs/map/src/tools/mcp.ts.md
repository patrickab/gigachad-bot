# `src/tools/mcp.ts`

The MCP side of the tool server (contract `tool-server`, "/mcp"), on the official `@modelcontextprotocol/sdk`: one…

## Directory

- [`src/tools/`](../tools.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`src/tools/types.ts`](types.ts.md)

## Imported by

- [`src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FinishedCall`](#interface-FinishedCall) | type | ×1 | ×1 |  | `src/tools/mcp.ts:34-40` |
| [`McpServerSide`](#interface-McpServerSide) | type | ×1 | ×1 |  | `src/tools/mcp.ts:42-48` |
| [`handleMcpRequest`](#interface-handleMcpRequest) | function | ×1 | ×1 | Answers one `/mcp` request of an authenticated caller. | `src/tools/mcp.ts:53-62` |
| [`McpCaller`](#interface-McpCaller) | type | ×0 | ×0 |  | `src/tools/mcp.ts:27-32` |

<a id="interface-FinishedCall"></a>

**`FinishedCall`** · `src/tools/mcp.ts:34-40` · type · ×1 files · ×1 uses

```ts
export type FinishedCall
```

<a id="interface-McpServerSide"></a>

**`McpServerSide`** · `src/tools/mcp.ts:42-48` · type · ×1 files · ×1 uses

```ts
export type McpServerSide
```

<a id="interface-handleMcpRequest"></a>

**`handleMcpRequest`** · `src/tools/mcp.ts:53-62` · function · ×1 files · ×1 uses

```ts
export async function handleMcpRequest(request: Request, caller: McpCaller, side: McpServerSide): Promise<Response>
```

Answers one `/mcp` request of an authenticated caller.

<a id="interface-McpCaller"></a>

**`McpCaller`** · `src/tools/mcp.ts:27-32` · type · ×0 files · ×0 uses

```ts
export type McpCaller
```
