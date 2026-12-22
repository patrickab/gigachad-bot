# `src/tools`

Tool server kit: serves a consumer's tools as one MCP server over loopback HTTP to every thread of every harness

Consumers (gigachad-bot, agent-factory) hand their tools to one server; each thread reaches it through its own bearer token, which resolves to a session, a role and the tools that role may list and call. The MCP side is the official `@modelcontextprotocol/sdk`, stateless. The server wakes engine sessions through the engine contract (injected context where the session's harness declares `injectContext`, else a steer), hands a tool's UI-only output and its status lines and notices to the consumer instead of the model, and serves these to clients outside harness-bridge (fixed tokens) as a resumable event stream. `runRole` issues and binds the tokens for a role's `serverTools`; a separate helper lists the tools any HTTP MCP server offers with their definition sizes.

## Boundaries

- Must not import the t3 adapter (src/t3/): only the engine contract
- Only modules here import the MCP SDK at runtime; types.ts imports none of it, other entries reach this directory with `import type` only
- Consumers import it through the entry `harness-bridge/tools`

## Parent

- [`src/`](../src.md)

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

- [`src/`](../src.md)

## Imported by

- [`src/`](../src.md)
- [`src/roles/`](roles.md)
- [`src/t3/`](t3.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`McpToolSize`](tools/listTools.ts.md#interface-McpToolSize) | type | ×2 | ×2 | A tool's name as the server lists it and the characters of its definition (name, description, input schema). | `src/tools/listTools.ts:10` |
| [`ToolServer`](tools/types.ts.md#interface-ToolServer) | interface | ×2 | ×2 |  | `src/tools/types.ts:91-105` |
| [`ToolGrant`](tools/types.ts.md#interface-ToolGrant) | type | ×1 | ×2 |  | `src/tools/types.ts:107-114` |

**`McpToolSize`** · `src/tools/listTools.ts:10` · type · ×2 files · ×2 uses

```ts
export type McpToolSize
```

A tool's name as the server lists it and the characters of its definition (name, description, input schema).

**`ToolServer`** · `src/tools/types.ts:91-105` · interface · ×2 files · ×2 uses

```ts
export interface ToolServer
```

**`ToolGrant`** · `src/tools/types.ts:107-114` · type · ×1 files · ×2 uses

```ts
export type ToolGrant
```
