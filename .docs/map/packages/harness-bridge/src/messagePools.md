# `packages/harness-bridge/src/messagePools`

Lets agents that work together message each other: stores the messages, delivers them and gives agents the tool.

A pool is a group of agents that may contact each other. The application that owns the pools says who is in them and can write messages into them itself; storing, ordering, delivering and returning messages happens here, so that no message is lost or given twice when a process crashes.

An agent calls the tool, which finds the recipient through the owner and hands the message to the delivery; a message the application writes is only checked for its form and takes the same way from there. The delivery writes it to the store, one SQLite file that is the only record of what is still undelivered, lets the owner react, and then wakes the recipient: through the engine, or over the tool server's event stream for a session the engine does not run. A message leaves its inbox once its recipient holds it; a failed attempt stays in the store and is repeated, and what an ended recipient never received goes back to its sender. Messages to a post, an address for whoever is in charge of something, wait until the owner fetches and confirms them, which needs no tool server.

## Boundaries

- Imports no engine adapter and names no agent program; from the tool server it imports only types
- The tool server reaches the pools only through the seam in sessionDelivery.ts; applications use only the package entry index.ts

## Where to change

- Change what an agent reads of a message or how it is told to answer: `packages/harness-bridge/src/messagePools/agentText.ts`
- Change how long delivered messages are kept: `packages/harness-bridge/src/messagePools/index.ts`
- Change which messages of the application itself are refused as malformed: `packages/harness-bridge/src/messagePools/newMessage.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`agentText.ts`](messagePools/agentText.ts.md)             | Words a pool message as the text an agent reads and as a one-line summary for people. |
| [`delivery.ts`](messagePools/delivery.ts.md)               | Delivers stored agent-to-agent messages, returns undeliverable ones and runs the owner's reactions. |
| [`index.ts`](messagePools/index.ts.md)                     | Entry of the message pools: opens them over one store so that agents can message each other. |
| [`newMessage.ts`](messagePools/newMessage.ts.md)           | Checks the form of a message the owner's program writes itself. |
| [`sessionDelivery.ts`](messagePools/sessionDelivery.ts.md) | Defines how the message pools and the tool server work together to get messages into sessions. |
| [`store.ts`](messagePools/store.ts.md)                     | The message store of the message pools: one SQLite file with one inbox per address, in the order stored. |
| [`tool.ts`](messagePools/tool.ts.md)                       | The one tool through which agents use their pools. |
| [`types.ts`](messagePools/types.ts.md)                     | Public types of the message pools: what their owner implements and what it gets back. |

## Entry points

- [`packages/harness-bridge/src/messagePools/index.ts`](messagePools/index.ts.md) — Agent-to-agent messaging

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/tools/`](tools.md)

## Imported by

- [`packages/harness-bridge/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessagePools`](messagePools/types.ts.md#interface-MessagePools) | interface | ×1 | ×1 | The open pools of one message store. What the tool or `post` answered as stored survives a crash and a restart. | `packages/harness-bridge/src/messagePools/types.ts:116-146` |
| [`OfferedMessage`](messagePools/sessionDelivery.ts.md#interface-OfferedMessage) | type | ×1 | ×1 | The data of a `message` event. | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:16` |
| [`sessionDeliveryOf`](messagePools/sessionDelivery.ts.md#interface-sessionDeliveryOf) | function | ×1 | ×1 | Throws `EngineError` `invalid_input` for pools `openMessagePools` did not make. | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:40-44` |

**`MessagePools`** · `packages/harness-bridge/src/messagePools/types.ts:116-146` · interface · ×1 files · ×1 uses

```ts
export interface MessagePools
```

The open pools of one message store. What the tool or `post` answered as stored survives a crash and a restart.
- A plain session is woken with its message, for which the pools need a tool server; a message to a post waits for
  `pending` and `confirm`
- Each address gets its messages in the order stored, across its pools. A failed attempt is repeated at least once a
  minute
- What an address can no longer receive goes back to its sender as `returned`, once; it is dropped and logged when
  the sender ended too
- Undelivered messages are kept without limit; delivered ones, open questions included, stay readable and answerable
  for 30 days at least

**`OfferedMessage`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:16` · type · ×1 files · ×1 uses

```ts
export type OfferedMessage
```

The data of a `message` event.

**`sessionDeliveryOf`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:40-44` · function · ×1 files · ×1 uses

```ts
export function sessionDeliveryOf(pools: MessagePools): SessionDelivery
```

Throws `EngineError` `invalid_input` for pools `openMessagePools` did not make.
