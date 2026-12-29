# `packages/harness-bridge/src/tools`

The tool server kit: lets a program offer its own tools to agent threads of any harness over local HTTP.

A harness is a coding agent program such as Pi or Claude Code. A consumer defines its tools once, and every harness calls them over MCP, the protocol agents use for outside tools. Messages also go the other way: through the server the consumer can wake a session or show a status line or notice for it.

The consumer starts the server with its tools and gets a grant per thread, whose access token works only once it is bound to a session. A request on the loopback server is authenticated first, then the MCP part lists or runs only the tools its token names; a tool may list a different description and input schema per role. Calls of tools marked to run in order wait their turn, so that one thread's calls take effect in the order its client numbered them, although they arrive in any order. Sessions run by the engine are woken through it, while clients started elsewhere use fixed tokens and read a resumable event stream of wake lines; status lines and notices go to the consumer's callback instead. When the consumer passes message pools (agents that message each other), the same stream carries their messages and a confirm route records their receipt; what to send is decided by the pools. Bound tokens are kept in an optional state file so running threads survive a restart of the consumer when it listens on the same port again; the consumer asks the server for a session's latest grant instead of reading that file. The event history and the call order are in memory and lost.

## Boundaries

- Depends on the engine contract and the message pools' types and session delivery seam, and never loads an engine adapter
- The package's root entry never loads the MCP SDK; outside this directory the Pi adapter imports the SDK's JSON Schema validator, so `harness-bridge/pi` loads that part
- Tool input is not checked against a tool's schema here; the tool must do it

## Where to change

- Change how sessions are woken or how status lines and notices reach the consumer: `packages/harness-bridge/src/tools/sessionEvents.ts`, `packages/harness-bridge/src/tools/toolServer.ts`, `packages/harness-bridge/src/tools/types.ts`
- Change how access is granted, stored or revoked: `packages/harness-bridge/src/tools/tokenStore.ts`, `packages/harness-bridge/src/tools/toolServer.ts`
- Change which calls wait for which, or how long: `packages/harness-bridge/src/tools/callOrder.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`callOrder.ts`](tools/callOrder.ts.md)                       | Runs a thread's calls of order-sensitive tools one after another, although they arrive in any order. |
| [`failedBrowserCommand.ts`](tools/failedBrowserCommand.ts.md) | Words what an agent reads after a browser command that failed on the page: the error and the page as it is now. |
| [`index.ts`](tools/index.ts.md)                               | Package entry of the tool server kit, which serves a consumer's own tools to agent threads. |
| [`mcp.ts`](tools/mcp.ts.md)                                   | Answers the MCP requests with which agent threads list and call the consumer's tools. |
| [`sessionEvents.ts`](tools/sessionEvents.ts.md)               | Keeps and streams live events for agent clients that connect on their own and cannot be woken by the engine. |
| [`tokenStore.ts`](tools/tokenStore.ts.md)                     | Keeps the access tokens of the tool server and says which session, role and tools each one stands for. |
| [`toolServer.ts`](tools/toolServer.ts.md)                     | Runs the local HTTP server through which every agent thread reaches the consumer's own tools. |
| [`types.ts`](tools/types.ts.md)                               | Types of the tool server kit: how a consumer defines tools, starts the server and grants threads access. |

## Entry points

- [`packages/harness-bridge/src/tools/index.ts`](tools/index.ts.md) — The tool server kit, imported as `harness-bridge/tools`

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/messagePools/`](messagePools.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/`](messagePools.md)
- [`packages/harness-bridge/src/roles/`](roles.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Tool`](tools/types.ts.md#interface-Tool) | type | ×2 | ×4 |  | `packages/harness-bridge/src/tools/types.ts:31-46` |
| [`ToolContext`](tools/types.ts.md#interface-ToolContext) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/types.ts:50-56` |
| [`ToolGrant`](tools/types.ts.md#interface-ToolGrant) | type | ×1 | ×3 |  | `packages/harness-bridge/src/tools/types.ts:120-127` |
| [`ToolResult`](tools/types.ts.md#interface-ToolResult) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/types.ts:58-66` |
| [`ToolServer`](tools/types.ts.md#interface-ToolServer) | interface | ×1 | ×1 |  | `packages/harness-bridge/src/tools/types.ts:88-103` |

**`Tool`** · `packages/harness-bridge/src/tools/types.ts:31-46` · type · ×2 files · ×4 uses

```ts
export type Tool
```

**`ToolContext`** · `packages/harness-bridge/src/tools/types.ts:50-56` · type · ×1 files · ×1 uses

```ts
export type ToolContext
```

**`ToolGrant`** · `packages/harness-bridge/src/tools/types.ts:120-127` · type · ×1 files · ×3 uses

```ts
export type ToolGrant
```

**`ToolResult`** · `packages/harness-bridge/src/tools/types.ts:58-66` · type · ×1 files · ×1 uses

```ts
export type ToolResult
```

**`ToolServer`** · `packages/harness-bridge/src/tools/types.ts:88-103` · interface · ×1 files · ×1 uses

```ts
export interface ToolServer
```
