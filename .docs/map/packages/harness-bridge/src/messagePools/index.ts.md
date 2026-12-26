# `packages/harness-bridge/src/messagePools/index.ts`

Package entry `harness-bridge/message-pools`: agents that share a pool message each other.

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/agentText.ts`](agentText.ts.md)
- [`packages/harness-bridge/src/messagePools/delivery.ts`](delivery.ts.md)
- [`packages/harness-bridge/src/messagePools/sessionDelivery.ts`](sessionDelivery.ts.md)
- [`packages/harness-bridge/src/messagePools/store.ts`](store.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](tool.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Address`](types.ts.md#interface-Address) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:17` |
| [`MessageId`](types.ts.md#interface-MessageId) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:18` |
| [`MessagePools`](types.ts.md#interface-MessagePools) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:19` |
| [`Pool`](types.ts.md#interface-Pool) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:20` |
| [`PoolMember`](types.ts.md#interface-PoolMember) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:21` |
| [`PoolMessage`](types.ts.md#interface-PoolMessage) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:22` |
| [`PoolOwner`](types.ts.md#interface-PoolOwner) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:23` |
| [`PostAddress`](types.ts.md#interface-PostAddress) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:24` |
| [`Seat`](types.ts.md#interface-Seat) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:25` |
| [`Standing`](types.ts.md#interface-Standing) | re-export | ×0 | ×0 | from packages/harness-bridge/src/messagePools/types.ts | `packages/harness-bridge/src/messagePools/index.ts:26` |
| [`openMessagePools`](#interface-openMessagePools) | function | ×0 | ×0 | Opens the pools of one message store; hand them to `createToolServer` as `messagePools`, with the same `engine`. | `packages/harness-bridge/src/messagePools/index.ts:37-83` |

<a id="interface-Address"></a>

**`Address`** · `packages/harness-bridge/src/messagePools/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Address)

<a id="interface-MessageId"></a>

**`MessageId`** · `packages/harness-bridge/src/messagePools/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-MessageId)

<a id="interface-MessagePools"></a>

**`MessagePools`** · `packages/harness-bridge/src/messagePools/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-MessagePools)

<a id="interface-Pool"></a>

**`Pool`** · `packages/harness-bridge/src/messagePools/index.ts:20` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Pool)

<a id="interface-PoolMember"></a>

**`PoolMember`** · `packages/harness-bridge/src/messagePools/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PoolMember)

<a id="interface-PoolMessage"></a>

**`PoolMessage`** · `packages/harness-bridge/src/messagePools/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PoolMessage)

<a id="interface-PoolOwner"></a>

**`PoolOwner`** · `packages/harness-bridge/src/messagePools/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PoolOwner)

<a id="interface-PostAddress"></a>

**`PostAddress`** · `packages/harness-bridge/src/messagePools/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-PostAddress)

<a id="interface-Seat"></a>

**`Seat`** · `packages/harness-bridge/src/messagePools/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Seat)

<a id="interface-Standing"></a>

**`Standing`** · `packages/harness-bridge/src/messagePools/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md#interface-Standing)

<a id="interface-openMessagePools"></a>

**`openMessagePools`** · `packages/harness-bridge/src/messagePools/index.ts:37-83` · function · ×0 files · ×0 uses

```ts
export async function openMessagePools(options: {
  owner: PoolOwner;
  engine: Engine;
  statePath: string;
}): Promise<MessagePools>
```

Opens the pools of one message store; hand them to `createToolServer` as `messagePools`, with the same `engine`.
- `statePath`: file of the message store; its directory is created
- Rejects when the store cannot be read, or while other pools hold it open, also those of another process
