# `packages/harness-bridge/src/messagePools/delivery.ts`

Moves the stored messages of the message pools: to sessions, back to their senders, and to the owner's reaction.

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/sessionDelivery.ts`](sessionDelivery.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createDelivery`](#interface-createDelivery) | function | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/delivery.ts:29-256` |
| [`Delivery`](#interface-Delivery) | interface | ×0 | ×0 |  | `packages/harness-bridge/src/messagePools/delivery.ts:16-27` |

<a id="interface-createDelivery"></a>

**`createDelivery`** · `packages/harness-bridge/src/messagePools/delivery.ts:29-256` · function · ×1 files · ×1 uses

```ts
export function createDelivery(options: {
  owner: PoolOwner;
  engine: Engine;
  store: MessageStore;
  agentText(message: PoolMessage): Promise<{ text: string; summary: string }>;
  /** Longest time until a failed attempt or reaction is repeated; default at most 60 s. */
  retryIntervalMs?: number;
}): Delivery
```

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/messagePools/delivery.ts:16-27` · interface · ×0 files · ×0 uses

```ts
export interface Delivery extends SessionDelivery
```
