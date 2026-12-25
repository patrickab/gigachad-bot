# `packages/harness-bridge/src/tools/mcp.ts`

Answers the MCP requests with which agent threads list and call the consumer's tools.

MCP is the protocol through which agent harnesses use outside tools. The tool server's HTTP layer authenticates a request and passes it here; this code runs the tool and hands the finished call back for the parts that go to the UI.

Consumes:
- An already authenticated caller, with the role and tool names of its token
- The official MCP SDK

Provides:
- Tool listing and tool calls, limited to what the caller's token names
- A context per call through which a tool can wake its session or set status lines and notices, also after it returned

Invariants:
- Each request gets its own SDK server and transport, with no MCP session id, so clients go on working after a restart of the consumer
- A tool the token does not name is refused as invalid parameters and never runs
- UI-only output never enters the MCP result
- The root entry `harness-bridge` does not load the MCP SDK; `harness-bridge/pi` does, since the Pi adapter imports the SDK's JSON Schema validator (`src/pi/structuredOutput.ts`)

Facts:
- A tool that throws becomes an error result for the model, not a protocol error
- A fixed-token call must name its session, in the call's `_meta` or in the `Harness-Bridge-Session` header
- The metadata key for Claude Code's tool call id is not verified against a real client
- Tool input is not checked against the tool's schema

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
| [`FinishedCall`](#interface-FinishedCall) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:38-44` |
| [`McpServerSide`](#interface-McpServerSide) | type | ×1 | ×1 |  | `packages/harness-bridge/src/tools/mcp.ts:46-55` |
| [`handleMcpRequest`](#interface-handleMcpRequest) | function | ×1 | ×1 | Answers one `/mcp` request of an authenticated caller. | `packages/harness-bridge/src/tools/mcp.ts:60-67` |
| [`McpCaller`](#interface-McpCaller) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/mcp.ts:31-36` |

<a id="interface-FinishedCall"></a>

**`FinishedCall`** · `packages/harness-bridge/src/tools/mcp.ts:38-44` · type · ×1 files · ×1 uses

```ts
export type FinishedCall
```

<a id="interface-McpServerSide"></a>

**`McpServerSide`** · `packages/harness-bridge/src/tools/mcp.ts:46-55` · type · ×1 files · ×1 uses

```ts
export type McpServerSide
```

<a id="interface-handleMcpRequest"></a>

**`handleMcpRequest`** · `packages/harness-bridge/src/tools/mcp.ts:60-67` · function · ×1 files · ×1 uses

```ts
export async function handleMcpRequest(request: Request, caller: McpCaller, side: McpServerSide): Promise<Response>
```

Answers one `/mcp` request of an authenticated caller.

<a id="interface-McpCaller"></a>

**`McpCaller`** · `packages/harness-bridge/src/tools/mcp.ts:31-36` · type · ×0 files · ×0 uses

```ts
export type McpCaller
```
