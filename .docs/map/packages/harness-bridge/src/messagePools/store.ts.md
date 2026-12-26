# `packages/harness-bridge/src/messagePools/store.ts`

The message store of the message pools: one SQLite file with one inbox per address, in the order stored.

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/delivery.ts`](delivery.ts.md)
- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageDraft`](#interface-MessageDraft) | type | ×2 | ×2 | `PoolMessage` without `id` and `at`, kept as a union over `kind`. | `packages/harness-bridge/src/messagePools/store.ts:35` |
| [`MessageStore`](#interface-MessageStore) | interface | ×2 | ×3 |  | `packages/harness-bridge/src/messagePools/store.ts:57-80` |
| [`StoredMessageError`](#interface-StoredMessageError) | class | ×2 | ×2 | The message is in the store, so sending it again would give it twice. | `packages/harness-bridge/src/messagePools/store.ts:51-55` |
| [`Question`](#interface-Question) | type | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/store.ts:36` |
| [`QuestionClosedError`](#interface-QuestionClosedError) | class | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/store.ts:38-42` |
| [`UnknownMessageError`](#interface-UnknownMessageError) | class | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/store.ts:44-48` |
| [`openMessageStore`](#interface-openMessageStore) | function | ×1 | ×1 | Rejects when the file cannot be read, has a newer format, or another open store holds it. Creates the directory. | `packages/harness-bridge/src/messagePools/store.ts:83-86` |

<a id="interface-MessageDraft"></a>

**`MessageDraft`** · `packages/harness-bridge/src/messagePools/store.ts:35` · type · ×2 files · ×2 uses

```ts
export type MessageDraft
```

`PoolMessage` without `id` and `at`, kept as a union over `kind`.

<a id="interface-MessageStore"></a>

**`MessageStore`** · `packages/harness-bridge/src/messagePools/store.ts:57-80` · interface · ×2 files · ×3 uses

```ts
export interface MessageStore
```

<a id="interface-StoredMessageError"></a>

**`StoredMessageError`** · `packages/harness-bridge/src/messagePools/store.ts:51-55` · class · ×2 files · ×2 uses

```ts
export class StoredMessageError extends EngineError
```

The message is in the store, so sending it again would give it twice.

<a id="interface-Question"></a>

**`Question`** · `packages/harness-bridge/src/messagePools/store.ts:36` · type · ×1 files · ×1 uses

```ts
export type Question
```

<a id="interface-QuestionClosedError"></a>

**`QuestionClosedError`** · `packages/harness-bridge/src/messagePools/store.ts:38-42` · class · ×1 files · ×1 uses

```ts
export class QuestionClosedError extends Error
```

<a id="interface-UnknownMessageError"></a>

**`UnknownMessageError`** · `packages/harness-bridge/src/messagePools/store.ts:44-48` · class · ×1 files · ×1 uses

```ts
export class UnknownMessageError extends Error
```

<a id="interface-openMessageStore"></a>

**`openMessageStore`** · `packages/harness-bridge/src/messagePools/store.ts:83-86` · function · ×1 files · ×1 uses

```ts
export async function openMessageStore(statePath: string): Promise<MessageStore>
```

Rejects when the file cannot be read, has a newer format, or another open store holds it. Creates the directory.
