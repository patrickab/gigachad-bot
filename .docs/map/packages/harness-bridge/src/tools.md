# `packages/harness-bridge/src/tools`

?

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`index.ts`](tools/index.ts.md)                 | Entry `harness-bridge/tools`: the tool server kit, built on the engine contract only (no t3 adapter import). |
| [`listTools.ts`](tools/listTools.ts.md)         | Lists the tools an HTTP MCP server offers, with the size of each tool's definition in characters. |
| [`mcp.ts`](tools/mcp.ts.md)                     | The MCP side of the tool server (contract `tool-server`, "/mcp"), on the official `@modelcontextprotocol/sdk`: one… |
| [`sessionEvents.ts`](tools/sessionEvents.ts.md) | Wake lines, UI-only parts, status lines and notices of sessions the engine does not wake (fixed-token clients), served… |
| [`tokenStore.ts`](tools/tokenStore.ts.md)       | The tool server's tokens (contract `tool-server`, "Tokens"): issued tokens (one per thread, bound to its session) and… |
| [`toolServer.ts`](tools/toolServer.ts.md)       | Creates the tool server (contract `tool-server`): one loopback HTTP server that is the MCP server of every thread. |
| [`types.ts`](tools/types.ts.md)                 | Types of the tool server kit (`harness-bridge/tools`): one MCP server over HTTP that serves a consumer's tools to every… |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/roles/`](roles.md)
- [`packages/harness-bridge/src/t3/`](t3.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`McpToolSize`](tools/listTools.ts.md#interface-McpToolSize) | type | ×2 | ×2 | A tool's name as the server lists it and the characters of its definition (name, description, input schema). | `packages/harness-bridge/src/tools/listTools.ts:10` |
| [`ToolServer`](tools/types.ts.md#interface-ToolServer) | interface | ×2 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:91-105` |
| [`ToolGrant`](tools/types.ts.md#interface-ToolGrant) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:107-114` |

**`McpToolSize`** · `packages/harness-bridge/src/tools/listTools.ts:10` · type · ×2 files · ×2 uses

```ts
export type McpToolSize
```

A tool's name as the server lists it and the characters of its definition (name, description, input schema).

**`ToolServer`** · `packages/harness-bridge/src/tools/types.ts:91-105` · interface · ×2 files · ×2 uses

```ts
export interface ToolServer
```

**`ToolGrant`** · `packages/harness-bridge/src/tools/types.ts:107-114` · type · ×1 files · ×2 uses

```ts
export type ToolGrant
```
