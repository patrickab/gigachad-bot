# `packages/harness-bridge/src/tools/toolServer.ts`

The harness-bridge tool server kit: one loopback MCP server with bearer-token grants, and wake of bound sessions.

wake of a session with a bound issued token calls engine.getSession and engine.harnesses to see whether its harness declares injectContext, then injectContext(react true) else a steer send; so a wake needs an engine that knows the bound session id.

Consumes:
- Engine.getSession, harnesses, injectContext, send

Provides:
- createToolServer(options): ToolServer with issue, revoke, wake, status, notice, close

Invariants:
- A wake line is one line of 1 to 500 characters
- Tokens and their bound sessions persist in statePath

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
