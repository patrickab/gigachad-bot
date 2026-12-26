# `packages/harness-bridge/src/tools/mcp.ts`

Answers the MCP requests with which agent threads list and call the consumer's tools.

MCP is the protocol through which agent harnesses use outside tools. The tool server's HTTP layer authenticates a request and passes it here; this code runs the tool and hands the finished call back for the parts that go to the UI.

Consumes:
- An already authenticated caller, with the role and tool names of its token
- The official MCP SDK
- The call order of `callOrder.ts`, on a server with a tool marked `inOrder`

Provides:
- Tool listing and tool calls, limited to what the caller's token names; a tool's `listingFor` decides what a role is listed
- Calls of marked tools held until their turn, with progress like a running call
- A context per call through which a tool can wake its session or set status lines and notices, also after it returned

Invariants:
- Each request gets its own SDK server and transport, with no MCP session id, so clients go on working after a restart of the consumer
- A tool the token does not name is refused as invalid parameters and never runs
- UI-only output never enters the MCP result
- The root entry `harness-bridge` does not load the MCP SDK; `harness-bridge/pi` does, since the Pi adapter imports the SDK's JSON Schema validator (`src/pi/structuredOutput.ts`)
- A call gets a turn only when the handler will end it: the SDK passes it on and it names a session; a turn of a request answered with an HTTP error is ended too

Facts:
- A request is counted for the call order when its body is read, before the SDK handles it
- Calls sent in a JSON-RPC batch are counted but not ordered
- A tool that throws becomes an error result for the model, not a protocol error
- A fixed-token call must name its session, in the call's `_meta` or in the `Harness-Bridge-Session` header
- The metadata key for Claude Code's tool call id is not verified against a real client
- Tool input is not checked against the tool's schema

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/tools/callOrder.ts`](callOrder.ts.md)
- [`packages/harness-bridge/src/tools/tokenStore.ts`](tokenStore.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FinishedCall`](#interface-FinishedCall) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:47-53` |
| [`McpServerSide`](#interface-McpServerSide) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:55-67` |
| [`RunningCalls`](#interface-RunningCalls) | class | ×1 | ×1 | The tool calls running on one tool server, by who may cancel them: token, session and JSON-RPC request id. | `packages/harness-bridge/src/tools/mcp.ts:70-97` |
| [`handleMcpRequest`](#interface-handleMcpRequest) | function | ×1 | ×1 | Answers one `/mcp` request of an authenticated caller. | `packages/harness-bridge/src/tools/mcp.ts:106-116` |
| [`McpCaller`](#interface-McpCaller) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/mcp.ts:38-45` |

<a id="interface-FinishedCall"></a>

**`FinishedCall`** · `packages/harness-bridge/src/tools/mcp.ts:47-53` · type · ×1 files · ×1 uses

```ts
export type FinishedCall
```

<a id="interface-McpServerSide"></a>

**`McpServerSide`** · `packages/harness-bridge/src/tools/mcp.ts:55-67` · type · ×1 files · ×1 uses

```ts
export type McpServerSide
```

<a id="interface-RunningCalls"></a>

**`RunningCalls`** · `packages/harness-bridge/src/tools/mcp.ts:70-97` · class · ×1 files · ×1 uses

```ts
export class RunningCalls
```

The tool calls running on one tool server, by who may cancel them: token, session and JSON-RPC request id.

<a id="interface-handleMcpRequest"></a>

**`handleMcpRequest`** · `packages/harness-bridge/src/tools/mcp.ts:106-116` · function · ×1 files · ×1 uses

```ts
export async function handleMcpRequest(request: Request, caller: McpCaller, side: McpServerSide): Promise<Response>
```

Answers one `/mcp` request of an authenticated caller.

<a id="interface-McpCaller"></a>

**`McpCaller`** · `packages/harness-bridge/src/tools/mcp.ts:38-45` · type · ×0 files · ×0 uses

```ts
export type McpCaller
```
