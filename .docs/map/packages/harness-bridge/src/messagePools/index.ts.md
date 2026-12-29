# `packages/harness-bridge/src/messagePools/index.ts`

Entry of the message pools: opens them over one store so that agents can message each other.
Entry: Agent-to-agent messaging

Consumes:
- The engine and the consumer's pool owner
- A file path for the message store

Provides:
- `harness-bridge/message-pools`: opening the pools and the pool tool's listing

Invariants:
- Delivery is closed before the store
- The tool's name is given at the opening, so the text agents read never depends on an earlier call

State:
- The message store file, pruned of old delivered messages at opening and daily

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/agentText.ts`](agentText.ts.md)
- [`packages/harness-bridge/src/messagePools/delivery.ts`](delivery.ts.md)
- [`packages/harness-bridge/src/messagePools/newMessage.ts`](newMessage.ts.md)
- [`packages/harness-bridge/src/messagePools/sessionDelivery.ts`](sessionDelivery.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](tool.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Address`](types.ts.md#interface-Address) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:14` |
| [`MessageId`](types.ts.md#interface-MessageId) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:15` |
| [`MessagePools`](types.ts.md#interface-MessagePools) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:16` |
| [`MessageRecord`](types.ts.md#interface-MessageRecord) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:17` |
| [`NewPoolMessage`](types.ts.md#interface-NewPoolMessage) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:18` |
| [`Pool`](types.ts.md#interface-Pool) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:19` |
| [`PoolMember`](types.ts.md#interface-PoolMember) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:20` |
| [`PoolMessage`](types.ts.md#interface-PoolMessage) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:21` |
| [`PoolOwner`](types.ts.md#interface-PoolOwner) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:22` |
| [`PostAddress`](types.ts.md#interface-PostAddress) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:23` |
| [`Seat`](types.ts.md#interface-Seat) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:24` |
| [`Standing`](types.ts.md#interface-Standing) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:25` |
| [`openMessagePools`](#interface-openMessagePools) | function | ×0 | ×0 | Opens the pools of one message store. To reach sessions by their own id, hand them to `createToolServer` as… | `packages/harness-bridge/src/messagePools/index.ts:40-84` |
| [`poolToolListing`](tool.ts.md#interface-poolToolListing) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/tool.ts | `packages/harness-bridge/src/messagePools/index.ts:11` |

<a id="interface-Address"></a>

**`Address`** · `packages/harness-bridge/src/messagePools/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Address)

<a id="interface-MessageId"></a>

**`MessageId`** · `packages/harness-bridge/src/messagePools/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-MessageId)

<a id="interface-MessagePools"></a>

**`MessagePools`** · `packages/harness-bridge/src/messagePools/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-MessagePools)

<a id="interface-MessageRecord"></a>

**`MessageRecord`** · `packages/harness-bridge/src/messagePools/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-MessageRecord)

<a id="interface-NewPoolMessage"></a>

**`NewPoolMessage`** · `packages/harness-bridge/src/messagePools/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-NewPoolMessage)

<a id="interface-Pool"></a>

**`Pool`** · `packages/harness-bridge/src/messagePools/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Pool)

<a id="interface-PoolMember"></a>

**`PoolMember`** · `packages/harness-bridge/src/messagePools/index.ts:20` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PoolMember)

<a id="interface-PoolMessage"></a>

**`PoolMessage`** · `packages/harness-bridge/src/messagePools/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PoolMessage)

<a id="interface-PoolOwner"></a>

**`PoolOwner`** · `packages/harness-bridge/src/messagePools/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PoolOwner)

<a id="interface-PostAddress"></a>

**`PostAddress`** · `packages/harness-bridge/src/messagePools/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PostAddress)

<a id="interface-Seat"></a>

**`Seat`** · `packages/harness-bridge/src/messagePools/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Seat)

<a id="interface-Standing"></a>

**`Standing`** · `packages/harness-bridge/src/messagePools/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Standing)

<a id="interface-openMessagePools"></a>

**`openMessagePools`** · `packages/harness-bridge/src/messagePools/index.ts:40-84` · function · ×0 files · ×0 uses

```ts
export async function openMessagePools(options: {
  owner: PoolOwner;
  engine: Pick<Engine, "injectContext">;
  statePath: string;
  toolName: string;
  nameInTexts?: string;
  answeringCall?: AnsweringCall;
}): Promise<MessagePools>
```

Opens the pools of one message store. To reach sessions by their own id, hand them to `createToolServer` as
`messagePools`, with the same `engine`; posts need no tool server.
- `statePath`: file of the message store; its directory is created
- `toolName`: the name of the agents' tool
- `nameInTexts`: what the texts agents read call it, for agents that hold tools of several pools; default `toolName`
- `answeringCall`: for a recipient that answers by another tool than this one
- Rejects when the store cannot be read, or while other pools hold it open, also those of another process

<a id="interface-poolToolListing"></a>

**`poolToolListing`** · `packages/harness-bridge/src/messagePools/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/tool.ts`](tool.ts.md#interface-poolToolListing)
