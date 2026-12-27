# `packages/harness-bridge/src/messagePools/store.ts`

The message store of the message pools: one SQLite file with one inbox per address, in the order stored.

Consumes:
- `bun:sqlite`

Provides:
- Durable, idempotent writes of messages and their outcomes

Invariants:
- Every write is one transaction and durable when it returns, a power loss included
- The file stays locked while the store is open, so one store per file exists across all processes
- A file that cannot be read as a store of this format is refused and left as it is

State:
- The SQLite file, the only record of what is undelivered

Facts:
- `bun:sqlite` is imported at opening because programs that do not run on Bun load the package entry
- An answer closes its question in the same transaction as it is stored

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
| [`MessageDraft`](#interface-MessageDraft) | type | ×2 | ×2 | `PoolMessage` without `at`, kept as a union over `kind`; without an `id` the store gives one. | `packages/harness-bridge/src/messagePools/store.ts:33` |
| [`MessageStore`](#interface-MessageStore) | interface | ×2 | ×3 |  | `packages/harness-bridge/src/messagePools/store.ts:55-78` |
| [`Question`](#interface-Question) | type | ×2 | ×2 |  | `packages/harness-bridge/src/messagePools/store.ts:34` |
| [`StoredMessageError`](#interface-StoredMessageError) | class | ×2 | ×2 | The message is in the store, so sending it again would give it twice. | `packages/harness-bridge/src/messagePools/store.ts:49-53` |
| [`QuestionClosedError`](#interface-QuestionClosedError) | class | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/store.ts:36-40` |
| [`UnknownMessageError`](#interface-UnknownMessageError) | class | ×1 | ×2 |  | `packages/harness-bridge/src/messagePools/store.ts:42-46` |
| [`openMessageStore`](#interface-openMessageStore) | function | ×1 | ×1 | Rejects when the file cannot be read, has a newer format, or another open store holds it. Creates the directory. | `packages/harness-bridge/src/messagePools/store.ts:81-84` |

<a id="interface-MessageDraft"></a>

**`MessageDraft`** · `packages/harness-bridge/src/messagePools/store.ts:33` · type · ×2 files · ×2 uses

```ts
export type MessageDraft
```

`PoolMessage` without `at`, kept as a union over `kind`; without an `id` the store gives one.

<a id="interface-MessageStore"></a>

**`MessageStore`** · `packages/harness-bridge/src/messagePools/store.ts:55-78` · interface · ×2 files · ×3 uses

```ts
export interface MessageStore
```

<a id="interface-Question"></a>

**`Question`** · `packages/harness-bridge/src/messagePools/store.ts:34` · type · ×2 files · ×2 uses

```ts
export type Question
```

<a id="interface-StoredMessageError"></a>

**`StoredMessageError`** · `packages/harness-bridge/src/messagePools/store.ts:49-53` · class · ×2 files · ×2 uses

```ts
export class StoredMessageError extends EngineError
```

The message is in the store, so sending it again would give it twice.

<a id="interface-QuestionClosedError"></a>

**`QuestionClosedError`** · `packages/harness-bridge/src/messagePools/store.ts:36-40` · class · ×1 files · ×1 uses

```ts
export class QuestionClosedError extends EngineError
```

<a id="interface-UnknownMessageError"></a>

**`UnknownMessageError`** · `packages/harness-bridge/src/messagePools/store.ts:42-46` · class · ×1 files · ×2 uses

```ts
export class UnknownMessageError extends Error
```

<a id="interface-openMessageStore"></a>

**`openMessageStore`** · `packages/harness-bridge/src/messagePools/store.ts:81-84` · function · ×1 files · ×1 uses

```ts
export async function openMessageStore(statePath: string): Promise<MessageStore>
```

Rejects when the file cannot be read, has a newer format, or another open store holds it. Creates the directory.
