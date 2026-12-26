# `packages/harness-bridge/src/messagePools/tool.ts`

The one tool through which agents use their pools: list, send, ask, reply, read.

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/agentText.ts`](agentText.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createPoolTool`](#interface-createPoolTool) | function | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/tool.ts:65-76` |
| [`poolToolListing`](#interface-poolToolListing) | function | ×1 | ×0 | Name, description and input schema of the pool tool, for a program that offers it without a tool server. | `packages/harness-bridge/src/messagePools/tool.ts:61-63` |

<a id="interface-createPoolTool"></a>

**`createPoolTool`** · `packages/harness-bridge/src/messagePools/tool.ts:65-76` · function · ×1 files · ×1 uses

```ts
export function createPoolTool(options: PoolToolOptions): Tool
```

<a id="interface-poolToolListing"></a>

**`poolToolListing`** · `packages/harness-bridge/src/messagePools/tool.ts:61-63` · function · ×1 files · ×0 uses

```ts
export function poolToolListing(name: string): Pick<Tool, "name" | "description" | "inputSchema">
```

Name, description and input schema of the pool tool, for a program that offers it without a tool server.
