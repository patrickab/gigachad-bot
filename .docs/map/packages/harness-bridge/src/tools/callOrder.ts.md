# `packages/harness-bridge/src/tools/callOrder.ts`

The order of the calls of tools marked `inOrder` (./types.ts), per caller: bearer token and session. A harness sends…

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/mcp.ts`](mcp.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CallOrders`](#interface-CallOrders) | class | ×2 | ×3 |  | `packages/harness-bridge/src/tools/callOrder.ts:29-55` |
| [`ClientMessage`](#interface-ClientMessage) | type | ×1 | ×1 | What the order reads of a message a client posted. | `packages/harness-bridge/src/tools/callOrder.ts:17` |
| [`Turn`](#interface-Turn) | type | ×1 | ×2 | A marked call's place in its caller's order. | `packages/harness-bridge/src/tools/callOrder.ts:20-25` |

<a id="interface-CallOrders"></a>

**`CallOrders`** · `packages/harness-bridge/src/tools/callOrder.ts:29-55` · class · ×2 files · ×3 uses

```ts
export class CallOrders
```

<a id="interface-ClientMessage"></a>

**`ClientMessage`** · `packages/harness-bridge/src/tools/callOrder.ts:17` · type · ×1 files · ×1 uses

```ts
export type ClientMessage
```

What the order reads of a message a client posted.

<a id="interface-Turn"></a>

**`Turn`** · `packages/harness-bridge/src/tools/callOrder.ts:20-25` · type · ×1 files · ×2 uses

```ts
export type Turn
```

A marked call's place in its caller's order.
