# `packages/harness-bridge/src/tools`

The tool server kit: lets a program offer its own tools to agent threads of any harness over local HTTP.

A harness is a coding agent program such as Pi or Claude Code. A consumer defines its tools once, and every harness calls them over MCP, the protocol agents use for outside tools. Messages also go the other way: a tool can wake the session that called it or show a status line or notice in the UI.

The consumer starts the server with its tools and gets a grant per thread, whose access token works only once it is bound to a session. A request on the loopback server is authenticated first, then the MCP part lists or runs only the tools its token names; text and images go to the model, UI-only output to the consumer. Sessions run by the engine are woken through it, while clients started elsewhere use fixed tokens and read a resumable event stream. Bound tokens are kept in an optional state file so running threads survive a restart of the consumer when it listens on the same port again; the event history is in memory and lost.

## Boundaries

- Depends on the engine contract only and never loads an engine adapter
- The package's root entry never loads the MCP SDK; outside this directory the Pi adapter imports the SDK's JSON Schema validator, so `harness-bridge/pi` loads that part
- Tool input is not checked against a tool's schema here; the tool must do it

## Where to change

- Give tools a new way to act on their session or the UI: `packages/harness-bridge/src/tools/mcp.ts`, `packages/harness-bridge/src/tools/toolServer.ts`, `packages/harness-bridge/src/tools/types.ts`
- Change how access is granted, stored or revoked: `packages/harness-bridge/src/tools/tokenStore.ts`, `packages/harness-bridge/src/tools/toolServer.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`index.ts`](tools/index.ts.md)                 | Package entry of the tool server kit, which serves a consumer's own tools to agent threads. |
| [`mcp.ts`](tools/mcp.ts.md)                     | Answers the MCP requests with which agent threads list and call the consumer's tools. |
| [`sessionEvents.ts`](tools/sessionEvents.ts.md) | Keeps and streams live events for agent clients that connect on their own and cannot be woken by the engine. |
| [`tokenStore.ts`](tools/tokenStore.ts.md)       | Keeps the access tokens of the tool server and says which session, role and tools each one stands for. |
| [`toolServer.ts`](tools/toolServer.ts.md)       | Runs the local HTTP server through which every agent thread reaches the consumer's own tools. |
| [`types.ts`](tools/types.ts.md)                 | Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access. |

## Entry points

- [`packages/harness-bridge/src/tools/index.ts`](tools/index.ts.md) — The tool server kit, imported as `harness-bridge/tools`

## Imports from

- [`packages/harness-bridge/src/`](../src.md)

## Imported by

- [`packages/harness-bridge/src/roles/`](roles.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolServer`](tools/types.ts.md#interface-ToolServer) | interface | ×2 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:91-105` |
| [`ToolGrant`](tools/types.ts.md#interface-ToolGrant) | type | ×1 | ×2 |  | `packages/harness-bridge/src/tools/types.ts:107-114` |

**`ToolServer`** · `packages/harness-bridge/src/tools/types.ts:91-105` · interface · ×2 files · ×2 uses

```ts
export interface ToolServer
```

**`ToolGrant`** · `packages/harness-bridge/src/tools/types.ts:107-114` · type · ×1 files · ×2 uses

```ts
export type ToolGrant
```
