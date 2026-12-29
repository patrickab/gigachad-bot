# `packages/harness-bridge/src/tools/mcp.ts`

Answers the MCP requests with which agent threads list and call the consumer's tools.

MCP is the protocol through which agent harnesses use outside tools. The tool server's HTTP layer authenticates a request and passes it here; this code runs the tool.

Consumes:
- An already authenticated caller, with the role and tool names of its token
- The official MCP SDK
- The call order of `callOrder.ts`, on a server with a tool marked `inOrder`

Provides:
- Tool listing and tool calls, limited to what the caller's token names; a tool's `listingFor`, possibly asynchronous, decides what a role and session is listed
- Calls of marked tools held until their turn, with progress like a running call
- A context per call with the calling session, the token's role and the abort signal

Invariants:
- Each request gets its own SDK server and transport, with no MCP session id, so clients go on working after a restart of the consumer
- A tool the token does not name is refused as invalid parameters and never runs
- The root entry `harness-bridge` does not load the MCP SDK; `harness-bridge/pi` does, since the Pi adapter imports the SDK's JSON Schema validator (`src/pi/structuredOutput.ts`)
- A call gets a turn only when the handler will end it: the SDK passes it on and it names a session; a turn of a request answered with an HTTP error is ended too

Facts:
- A fixed token's `listingFor` gets no session, even when the request names one in the `Harness-Bridge-Session` header
- A request is counted for the call order when its body is read, before the SDK handles it
- Calls sent in a JSON-RPC batch are counted but not ordered
- A tool that throws becomes an error result for the model, not a protocol error
- A fixed-token call must name its session, in the call's `_meta` or in the `Harness-Bridge-Session` header
- Tool input is not checked against the tool's schema
- A client with a fixed token that names its session only per call in `_meta`, not in the header, can wait up to 2 s on a marked call: its `initialize` and `tools/list` ids are not counted in that session's order
- A request naming no session enters no call order, because clients sharing a fixed token could otherwise release each other's calls too early
- A cancellation aborts nothing when two processes of one session use the same request id at once

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/tools/callOrder.ts`](callOrder.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`McpServerSide`](#interface-McpServerSide) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:30-37` |
| [`RunningCalls`](#interface-RunningCalls) | class | ×1 | ×1 | The tool calls running on one tool server, across its HTTP requests: a cancel arrives as a request of its own. | `packages/harness-bridge/src/tools/mcp.ts:40-68` |
| [`handleMcpRequest`](#interface-handleMcpRequest) | function | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:76-86` |
| [`McpCaller`](#interface-McpCaller) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/mcp.ts:23-28` |

<a id="interface-McpServerSide"></a>

**`McpServerSide`** · `packages/harness-bridge/src/tools/mcp.ts:30-37` · type · ×1 files · ×1 uses

```ts
export type McpServerSide
```

<a id="interface-RunningCalls"></a>

**`RunningCalls`** · `packages/harness-bridge/src/tools/mcp.ts:40-68` · class · ×1 files · ×1 uses

```ts
export class RunningCalls
```

The tool calls running on one tool server, across its HTTP requests: a cancel arrives as a request of its own.

<a id="interface-handleMcpRequest"></a>

**`handleMcpRequest`** · `packages/harness-bridge/src/tools/mcp.ts:76-86` · function · ×1 files · ×1 uses

```ts
export async function handleMcpRequest(request: Request, caller: McpCaller, side: McpServerSide): Promise<Response>
```

<a id="interface-McpCaller"></a>

**`McpCaller`** · `packages/harness-bridge/src/tools/mcp.ts:23-28` · type · ×0 files · ×0 uses

```ts
export type McpCaller
```
