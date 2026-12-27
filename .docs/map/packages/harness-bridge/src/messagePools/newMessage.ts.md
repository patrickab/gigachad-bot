# `packages/harness-bridge/src/messagePools/newMessage.ts`

Checks the form of a message the owner's program writes itself.

The program may pass on JSON it got from elsewhere, so the types prove nothing about the values.

Consumes:
- The new-message type of the pools

Provides:
- The message with its known fields only

Facts:
- Membership and which question is open are not judged here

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
