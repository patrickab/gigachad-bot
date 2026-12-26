# `packages/harness-bridge/src/tools/toolServer.ts`

Runs the local HTTP server through which every agent thread reaches the consumer's own tools.

A consumer gives it a set of tools, and threads of any harness call them over MCP, each with its own access token. It also carries messages the other way: a tool can wake the session that called it, or show a status line or notice in the UI.

Consumes:
- The engine, to wake the sessions it runs
- The consumer's tools and its callback for status lines and notices

Provides:
- `/mcp` for tool calls and `/sessions/<id>/events` as an event stream for fixed-token clients
- A grant per thread: an MCP entry to add to its agent definition, to bind and to revoke
- The grant last bound to a session (role, tools, MCP entry), so a consumer never reads the token file itself
- A wake with one line, or with a whole text for the agent, a line for the user and whether a turn has to start

Invariants:
- It listens on loopback only, and every request needs a valid bearer token before anything else
- How a session is woken depends on its harness's capabilities, never on the harness's name
- Sessions without a bound issued token get wakes, status lines and notices through the event stream
- A wake line, and the user's line of a wake with a text, is one line of at most 500 characters
- Revoking a grant or a session ends the calls of its tokens that wait for their turn

State:
- Open event streams, running calls and the call order live in memory; bound tokens stay in the state file after closing

Facts:
- A grant named after a restart has the entry it was issued with only when the server listens on the same port again
- A call order is kept only when a tool is marked `inOrder`
- There is no idle or request timeout on purpose: a tool call may block as long as its tool waits
- A wake injects context where the harness supports it, so it survives an interrupt and is no user message; else it is sent as a steering message
- A wake that asks for no turn asks for one all the same where the harness cannot take context while idle: an idle session would refuse it
- The event stream carries only the line of a wake, so a text of its own never reaches a fixed-token client
- The event stream refuses issued tokens with 401; an expired cursor answers 410
- Duplicate tool names, equal fixed tokens and grants naming unknown tools are refused

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/tools/callOrder.ts`](callOrder.ts.md)
- [`packages/harness-bridge/src/tools/mcp.ts`](mcp.ts.md)
- [`packages/harness-bridge/src/tools/sessionEvents.ts`](sessionEvents.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createToolServer`](#interface-createToolServer) | function | ×0 | ×0 |  | `packages/harness-bridge/src/tools/toolServer.ts:28-162` |

<a id="interface-createToolServer"></a>

**`createToolServer`** · `packages/harness-bridge/src/tools/toolServer.ts:28-162` · function · ×0 files · ×0 uses

```ts
export async function createToolServer(options: ToolServerOptions): Promise<RunningToolServer>
```
