# `packages/harness-bridge/src/messagePools/types.ts`

Public types of the message pools: what their owner implements and what it gets back.

Consumes:
- The engine contract and the tool server's `Tool`, as types only

Provides:
- The contract of `PoolOwner` and `MessagePools`

Invariants:
- The owner's `seatsOf`, `members` and `standing` agree, and reject rather than answer empty or `ended` when the truth cannot be found out
- For a post the owner stores the message id together with the state it changes in one step before it confirms, so a repeat after a crash is recognised
- `onStored` is idempotent by message id, may pause only for a question without a default, and calls neither the pool tool nor `post`, which would wait for itself

Facts:
- harness-bridge stores no membership: the owner is asked at each call

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/agentText.ts`](agentText.ts.md)
- [`packages/harness-bridge/src/messagePools/delivery.ts`](delivery.ts.md)
- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/messagePools/newMessage.ts`](newMessage.ts.md)
- [`packages/harness-bridge/src/messagePools/sessionDelivery.ts`](sessionDelivery.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](tool.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](../tools/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Address`](#interface-Address) | type | ×5 | ×22 | A plain session is addressed by its own id. No session id starts with `post:`. | `packages/harness-bridge/src/messagePools/types.ts:12` |
| [`PoolMessage`](#interface-PoolMessage) | type | ×5 | ×27 |  | `packages/harness-bridge/src/messagePools/types.ts:41-58` |
| [`PoolOwner`](#interface-PoolOwner) | interface | ×4 | ×8 | Implemented by the consumer. Computed at each call; harness-bridge stores none of it. | `packages/harness-bridge/src/messagePools/types.ts:76-92` |
| [`MessageId`](#interface-MessageId) | type | ×3 | ×4 |  | `packages/harness-bridge/src/messagePools/types.ts:13` |
| [`MessagePools`](#interface-MessagePools) | interface | ×3 | ×6 | The open pools of one message store. They belong to one tool server at most, which delivers to sessions; without one… | `packages/harness-bridge/src/messagePools/types.ts:109-143` |
| [`NewPoolMessage`](#interface-NewPoolMessage) | type | ×2 | ×2 | A message the owner's program writes itself. `id`: a UUID of its own, with which it can repeat the call safely. | `packages/harness-bridge/src/messagePools/types.ts:64` |
| [`PoolMember`](#interface-PoolMember) | type | ×2 | ×5 |  | `packages/harness-bridge/src/messagePools/types.ts:20-32` |
| [`PostAddress`](#interface-PostAddress) | type | ×2 | ×4 | Stands for whoever is in charge of something; the session behind it may change. Unique in one store. | `packages/harness-bridge/src/messagePools/types.ts:10` |
| [`Seat`](#interface-Seat) | type | ×2 | ×14 | What a session is in a pool. | `packages/harness-bridge/src/messagePools/types.ts:18` |
| [`DistributiveOmit`](#interface-DistributiveOmit) | type | ×1 | ×1 | `Omit` that keeps a union a union. | `packages/harness-bridge/src/messagePools/types.ts:61` |
| [`Pool`](#interface-Pool) | type | ×1 | ×0 |  | `packages/harness-bridge/src/messagePools/types.ts:15` |
| [`Standing`](#interface-Standing) | type | ×1 | ×0 |  | `packages/harness-bridge/src/messagePools/types.ts:34-39` |

<a id="interface-Address"></a>

**`Address`** · `packages/harness-bridge/src/messagePools/types.ts:12` · type · ×5 files · ×22 uses

```ts
export type Address
```

A plain session is addressed by its own id. No session id starts with `post:`.

<a id="interface-PoolMessage"></a>

**`PoolMessage`** · `packages/harness-bridge/src/messagePools/types.ts:41-58` · type · ×5 files · ×27 uses

```ts
export type PoolMessage
```

<a id="interface-PoolOwner"></a>

**`PoolOwner`** · `packages/harness-bridge/src/messagePools/types.ts:76-92` · interface · ×4 files · ×8 uses

```ts
export interface PoolOwner
```

Implemented by the consumer. Computed at each call; harness-bridge stores none of it.
- `seatsOf`, `members` and `standing` agree with each other; `standing` answers `member` for every address in
  `members`
- They reject when the truth cannot be found out, instead of answering empty or `ended`
- For a post the owner fetches with `pending`, stores the message id together with the state it changes in one step,
  then calls `confirm`. After a crash between the two, `pending` answers the message again; the stored id tells that
  it was handled
- The owner resolves the session behind a post each time it starts a turn, never once for all

<a id="interface-MessageId"></a>

**`MessageId`** · `packages/harness-bridge/src/messagePools/types.ts:13` · type · ×3 files · ×4 uses

```ts
export type MessageId
```

<a id="interface-MessagePools"></a>

**`MessagePools`** · `packages/harness-bridge/src/messagePools/types.ts:109-143` · interface · ×3 files · ×6 uses

```ts
export interface MessagePools
```

The open pools of one message store. They belong to one tool server at most, which delivers to sessions; without one
everything works except reaching sessions addressed by their own id.
- Stored before the tool or `post` answers: a message whose id was answered survives a crash and a restart
- One inbox per address across its pools. A message reaches its address only after every earlier one there was
  delivered, returned or confirmed
- A plain session is woken with its message. A message to a post is never pushed: only `pending` and `confirm` move
  it
- Before each delivery attempt and before each `pending` answer, `standing` is asked. For `ended` and `unknown` the
  undelivered messages go back to their sender as `returned`, once each; a `returned` one whose sender also ended is
  dropped and logged
- A failed attempt keeps the message and is repeated, at least once a minute
- Undelivered messages are never pruned. Delivered ones, open questions included, stay readable and answerable for
  30 days at least

<a id="interface-NewPoolMessage"></a>

**`NewPoolMessage`** · `packages/harness-bridge/src/messagePools/types.ts:64` · type · ×2 files · ×2 uses

```ts
export type NewPoolMessage
```

A message the owner's program writes itself. `id`: a UUID of its own, with which it can repeat the call safely.

<a id="interface-PoolMember"></a>

**`PoolMember`** · `packages/harness-bridge/src/messagePools/types.ts:20-32` · type · ×2 files · ×5 uses

```ts
export type PoolMember
```

<a id="interface-PostAddress"></a>

**`PostAddress`** · `packages/harness-bridge/src/messagePools/types.ts:10` · type · ×2 files · ×4 uses

```ts
export type PostAddress
```

Stands for whoever is in charge of something; the session behind it may change. Unique in one store.

<a id="interface-Seat"></a>

**`Seat`** · `packages/harness-bridge/src/messagePools/types.ts:18` · type · ×2 files · ×14 uses

```ts
export type Seat
```

What a session is in a pool.

<a id="interface-DistributiveOmit"></a>

**`DistributiveOmit`** · `packages/harness-bridge/src/messagePools/types.ts:61` · type · ×1 files · ×1 uses

```ts
export type DistributiveOmit<Union, Key extends PropertyKey>
```

`Omit` that keeps a union a union.

<a id="interface-Pool"></a>

**`Pool`** · `packages/harness-bridge/src/messagePools/types.ts:15` · type · ×1 files · ×0 uses

```ts
export type Pool
```

<a id="interface-Standing"></a>

**`Standing`** · `packages/harness-bridge/src/messagePools/types.ts:34-39` · type · ×1 files · ×0 uses

```ts
export type Standing
```
