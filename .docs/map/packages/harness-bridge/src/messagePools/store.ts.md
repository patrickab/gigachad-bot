# `packages/harness-bridge/src/messagePools/store.ts`

The message store of the message pools: one SQLite file with one inbox per address, in the order stored.

Consumes:
- `bun:sqlite`

Provides:
- Durable writes of messages and their outcomes; an append with a stored id changes nothing
- Returning an undelivered message to its sender as one step that takes the original and stores a `returned` one

Invariants:
- Every write is one transaction and durable when it returns, a power loss included
- The file stays locked while the store is open, so one store per file exists across all processes
- A file that cannot be read as an intact store of this format is refused and left as it is

State:
- The SQLite file, the only record of what is undelivered and of which messages still await their reaction

Facts:
- There is no migration: a file of another format number is refused, so a schema change needs one
- Pruning deletes only messages that left their inbox before the given time and whose reaction resolved
- An open question stays open after it was delivered; an answer, a return or a drop closes it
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
| [`MessageDraft`](#interface-MessageDraft) | type | ×2 | ×2 | Without an `id` the store gives one. | `packages/harness-bridge/src/messagePools/store.ts:29` |
| [`MessageStore`](#interface-MessageStore) | interface | ×2 | ×3 |  | `packages/harness-bridge/src/messagePools/store.ts:51-79` |
| [`Question`](#interface-Question) | type | ×2 | ×2 |  | `packages/harness-bridge/src/messagePools/store.ts:30` |
| [`StoredMessageError`](#interface-StoredMessageError) | class | ×2 | ×2 | The message is in the store, so sending it again would give it twice. | `packages/harness-bridge/src/messagePools/store.ts:45-49` |
| [`QuestionClosedError`](#interface-QuestionClosedError) | class | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/store.ts:32-36` |
| [`UnknownMessageError`](#interface-UnknownMessageError) | class | ×1 | ×2 |  | `packages/harness-bridge/src/messagePools/store.ts:38-42` |
| [`openMessageStore`](#interface-openMessageStore) | function | ×1 | ×1 | Creates the file and its directory when missing. Rejects when another open store holds the file or it is no intact… | `packages/harness-bridge/src/messagePools/store.ts:85-88` |

<a id="interface-MessageDraft"></a>

**`MessageDraft`** · `packages/harness-bridge/src/messagePools/store.ts:29` · type · ×2 files · ×2 uses

```ts
export type MessageDraft
```

Without an `id` the store gives one.

<a id="interface-MessageStore"></a>

**`MessageStore`** · `packages/harness-bridge/src/messagePools/store.ts:51-79` · interface · ×2 files · ×3 uses

```ts
export interface MessageStore
```

<a id="interface-Question"></a>

**`Question`** · `packages/harness-bridge/src/messagePools/store.ts:30` · type · ×2 files · ×2 uses

```ts
export type Question
```

<a id="interface-StoredMessageError"></a>

**`StoredMessageError`** · `packages/harness-bridge/src/messagePools/store.ts:45-49` · class · ×2 files · ×2 uses

```ts
export class StoredMessageError extends EngineError
```

The message is in the store, so sending it again would give it twice.

<a id="interface-QuestionClosedError"></a>

**`QuestionClosedError`** · `packages/harness-bridge/src/messagePools/store.ts:32-36` · class · ×1 files · ×1 uses

```ts
export class QuestionClosedError extends EngineError
```

<a id="interface-UnknownMessageError"></a>

**`UnknownMessageError`** · `packages/harness-bridge/src/messagePools/store.ts:38-42` · class · ×1 files · ×2 uses

```ts
export class UnknownMessageError extends Error
```

<a id="interface-openMessageStore"></a>

**`openMessageStore`** · `packages/harness-bridge/src/messagePools/store.ts:85-88` · function · ×1 files · ×1 uses

```ts
export async function openMessageStore(statePath: string): Promise<MessageStore>
```

Creates the file and its directory when missing. Rejects when another open store holds the file or it is no intact
store of this format, and leaves it as it is.
