# `packages/harness-bridge/src/tools/callOrder.ts`

Runs a thread's calls of order-sensitive tools one after another, although they arrive in any order.

A harness sends the calls of one model turn at once. The order is rebuilt from the JSON-RPC request ids, which Pi's client numbers consecutively.

Consumes:
- Every posted message with a request id, per bearer token and session

Provides:
- A turn per marked call that says when it may run

Invariants:
- `initialize` restarts a caller's count
- Revoking a token ends its waiting calls

State:
- Arrived ids and marked calls in memory per token and session

Facts:
- A missing id is given up after 2 s and an earlier call is waited for at most 60 s, after which calls can overlap
- It relies on Pi's numbering, which a Pi upgrade could change
- Ids that are no integers keep the order of arrival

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
