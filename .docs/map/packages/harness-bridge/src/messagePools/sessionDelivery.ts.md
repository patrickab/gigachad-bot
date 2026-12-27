# `packages/harness-bridge/src/messagePools/sessionDelivery.ts`

Defines how the message pools and the tool server work together to get messages into sessions.

Consumes:
- A transport the tool server implements

Provides:
- The delivery interface the pools implement and the tool server calls
- A lookup from a pools object to its delivery

Invariants:
- Only pools made by `openMessagePools` have a delivery; others are refused `invalid_input`

State:
- A module-level weak map from pools to their delivery, so the public pools type does not show it

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/delivery.ts`](delivery.ts.md)
- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/tools/sessionEvents.ts`](../tools/sessionEvents.ts.md)
- [`packages/harness-bridge/src/tools/toolServer.ts`](../tools/toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OfferedMessage`](#interface-OfferedMessage) | type | ×1 | ×1 | The data of a `message` event (contract `outside-session-messages`). | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:19` |
| [`SessionDelivery`](#interface-SessionDelivery) | interface | ×1 | ×1 | What the pools offer the tool server. | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:26-38` |
| [`SessionTransport`](#interface-SessionTransport) | interface | ×1 | ×1 | What the tool server offers the pools for reaching sessions. | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:9-16` |
| [`registerSessionDelivery`](#interface-registerSessionDelivery) | function | ×1 | ×1 | Joins `delivery` to `pools`; called where the pools are made. | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:43-45` |
| [`sessionDeliveryOf`](#interface-sessionDeliveryOf) | function | ×1 | ×1 | Throws `EngineError` `invalid_input` for pools `openMessagePools` did not make. | `packages/harness-bridge/src/messagePools/sessionDelivery.ts:48-52` |

<a id="interface-OfferedMessage"></a>

**`OfferedMessage`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:19` · type · ×1 files · ×1 uses

```ts
export type OfferedMessage
```

The data of a `message` event (contract `outside-session-messages`).

<a id="interface-SessionDelivery"></a>

**`SessionDelivery`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:26-38` · interface · ×1 files · ×1 uses

```ts
export interface SessionDelivery
```

What the pools offer the tool server.
- A session id that starts with `post:` is no session: its stream is offered nothing and `confirm` answers `unknown`
- `streamOpened` and `confirm` never throw for a session the pools do not know: nothing is offered, `unknown`

<a id="interface-SessionTransport"></a>

**`SessionTransport`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:9-16` · interface · ×1 files · ×1 uses

```ts
export interface SessionTransport
```

What the tool server offers the pools for reaching sessions.

<a id="interface-registerSessionDelivery"></a>

**`registerSessionDelivery`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function registerSessionDelivery(pools: MessagePools, delivery: SessionDelivery): void
```

Joins `delivery` to `pools`; called where the pools are made.

<a id="interface-sessionDeliveryOf"></a>

**`sessionDeliveryOf`** · `packages/harness-bridge/src/messagePools/sessionDelivery.ts:48-52` · function · ×1 files · ×1 uses

```ts
export function sessionDeliveryOf(pools: MessagePools): SessionDelivery
```

Throws `EngineError` `invalid_input` for pools `openMessagePools` did not make.
