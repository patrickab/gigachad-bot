# `packages/harness-bridge/src/messagePools/delivery.ts`

Delivers stored agent-to-agent messages, returns undeliverable ones and runs the owner's reactions.

Message pools let agents message each other. This is the part that moves a stored message on: into a session, back to its sender when the recipient ended, and past the owner's reaction, repeating what failed.

Consumes:
- The message store
- The pool owner's standing of an address and its reaction to stored messages
- Keyed context injection of the engine and the tool server's session transport

Provides:
- At-least-once delivery, made harmless to repeat by the message id as key
- One delivery attempt at a time per address

Invariants:
- A message leaves its inbox only once its recipient holds it
- First reactions are called one after another in the order stored
- A send-back inside a reaction is not awaited, else it would wait for itself
- Every await can span `close`, so the pools check again before the next call or write
- Failed attempts are not remembered in memory: a repeating look finds them in the store

State:
- Attempts under way and first reaction calls in memory; everything to repeat is found again in the store

Facts:
- Failures are retried by a timer, every 30 s by default
- `post` with a stored id changes nothing: the store answers the stored message, also for an answer whose question is closed
- A first reaction call that hangs holds back every later message of all pools
- A failed reaction is repeated beside the first calls, so it holds back no new message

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
| [`createDelivery`](#interface-createDelivery) | function | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/delivery.ts:29-292` |
| [`Delivery`](#interface-Delivery) | interface | ×0 | ×0 |  | `packages/harness-bridge/src/messagePools/delivery.ts:12-27` |

<a id="interface-createDelivery"></a>

**`createDelivery`** · `packages/harness-bridge/src/messagePools/delivery.ts:29-292` · function · ×1 files · ×1 uses

```ts
export function createDelivery(options: {
  owner: PoolOwner;
  engine: Pick<Engine, "injectContext">;
  store: MessageStore;
  agentText(message: PoolMessage): Promise<{ text: string; summary: string }>;
  retryIntervalMs?: number;
}): Delivery
```

<a id="interface-Delivery"></a>

**`Delivery`** · `packages/harness-bridge/src/messagePools/delivery.ts:12-27` · interface · ×0 files · ×0 uses

```ts
export interface Delivery extends SessionDelivery
```
