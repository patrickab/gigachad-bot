# `packages/harness-bridge/src/messagePools/newMessage.ts`

Checks a message the owner's program writes itself (`MessagePools.post`) before it reaches the store.

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkedMessage`](#interface-checkedMessage) | function | ×1 | ×1 | A copy of `message` with its known fields; throws `EngineError` `invalid_input` when one is malformed. | `packages/harness-bridge/src/messagePools/newMessage.ts:11-32` |

<a id="interface-checkedMessage"></a>

**`checkedMessage`** · `packages/harness-bridge/src/messagePools/newMessage.ts:11-32` · function · ×1 files · ×1 uses

```ts
export function checkedMessage(message: NewPoolMessage): NewPoolMessage
```

A copy of `message` with its known fields; throws `EngineError` `invalid_input` when one is malformed.
