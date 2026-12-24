# `packages/harness-bridge/src/tools`

?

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
