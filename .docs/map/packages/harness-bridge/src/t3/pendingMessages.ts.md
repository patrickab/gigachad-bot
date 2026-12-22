# `packages/harness-bridge/src/t3/pendingMessages.ts`

Pending messages on the t3 fork (`pendingMessages`): the steer and follow-up messages the harness has not read.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3ConversationMessage`](#interface-T3ConversationMessage) | type | ×1 | ×2 | The fork's `message.updated` payload, as far as a follow-up's text is read. | `packages/harness-bridge/src/t3/pendingMessages.ts:36` |
| [`forgetDequeuedMessage`](#interface-forgetDequeuedMessage) | function | ×1 | ×1 | Drops the run's message text once the run has left the queue. | `packages/harness-bridge/src/t3/pendingMessages.ts:103-105` |
| [`isSamePendingList`](#interface-isSamePendingList) | function | ×1 | ×1 |  | `packages/harness-bridge/src/t3/pendingMessages.ts:88-90` |
| [`pendingMessagesOf`](#interface-pendingMessagesOf) | function | ×1 | ×1 | The unread steer and follow-up messages, oldest first. | `packages/harness-bridge/src/t3/pendingMessages.ts:70-86` |
| [`queuedMessageTexts`](#interface-queuedMessageTexts) | function | ×1 | ×1 | The texts of the queued runs' messages among `messages`, by message id. | `packages/harness-bridge/src/t3/pendingMessages.ts:114-118` |
| [`trackQueuedMessage`](#interface-trackQueuedMessage) | function | ×1 | ×1 | Keeps the message's text when it is the message of a queued run in `runs`. | `packages/harness-bridge/src/t3/pendingMessages.ts:93-100` |
| [`trackSteerItem`](#interface-trackSteerItem) | function | ×1 | ×2 | Keeps `item` in `unreadSteers` (by item id) while it is an unread steer, drops it otherwise. | `packages/harness-bridge/src/t3/pendingMessages.ts:108-111` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/pendingMessages.ts:28` |
| [`PendingSources`](#interface-PendingSources) | type | ×0 | ×0 | What the list derives from: the session's runs, the user messages' texts by id and its turn items. | `packages/harness-bridge/src/t3/pendingMessages.ts:41-47` |
| [`pendingMessages`](#interface-pendingMessages) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/pendingMessages.ts:51-67` |

<a id="interface-T3ConversationMessage"></a>

**`T3ConversationMessage`** · `packages/harness-bridge/src/t3/pendingMessages.ts:36` · type · ×1 files · ×2 uses

```ts
export type T3ConversationMessage
```

The fork's `message.updated` payload, as far as a follow-up's text is read.

<a id="interface-forgetDequeuedMessage"></a>

**`forgetDequeuedMessage`** · `packages/harness-bridge/src/t3/pendingMessages.ts:103-105` · function · ×1 files · ×1 uses

```ts
export function forgetDequeuedMessage(messageTexts: Map<string, string>, run: T3Run): void
```

Drops the run's message text once the run has left the queue.

<a id="interface-isSamePendingList"></a>

**`isSamePendingList`** · `packages/harness-bridge/src/t3/pendingMessages.ts:88-90` · function · ×1 files · ×1 uses

```ts
export function isSamePendingList(first: PendingMessage[], second: PendingMessage[]): boolean
```

<a id="interface-pendingMessagesOf"></a>

**`pendingMessagesOf`** · `packages/harness-bridge/src/t3/pendingMessages.ts:70-86` · function · ×1 files · ×1 uses

```ts
export function pendingMessagesOf({ runs, messageTexts, turnItems }: PendingSources): PendingMessage[]
```

The unread steer and follow-up messages, oldest first.

<a id="interface-queuedMessageTexts"></a>

**`queuedMessageTexts`** · `packages/harness-bridge/src/t3/pendingMessages.ts:114-118` · function · ×1 files · ×1 uses

```ts
export function queuedMessageTexts(runs: T3Run[], messages: T3ConversationMessage[]): Map<string, string>
```

The texts of the queued runs' messages among `messages`, by message id.

<a id="interface-trackQueuedMessage"></a>

**`trackQueuedMessage`** · `packages/harness-bridge/src/t3/pendingMessages.ts:93-100` · function · ×1 files · ×1 uses

```ts
export function trackQueuedMessage(
  messageTexts: Map<string, string>,
  runs: Iterable<T3Run>,
  message: T3ConversationMessage,
): void
```

Keeps the message's text when it is the message of a queued run in `runs`.

<a id="interface-trackSteerItem"></a>

**`trackSteerItem`** · `packages/harness-bridge/src/t3/pendingMessages.ts:108-111` · function · ×1 files · ×2 uses

```ts
export function trackSteerItem(unreadSteers: Map<string, T3TurnItem>, item: T3TurnItem): void
```

Keeps `item` in `unreadSteers` (by item id) while it is an unread steer, drops it otherwise.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/pendingMessages.ts:28` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-PendingSources"></a>

**`PendingSources`** · `packages/harness-bridge/src/t3/pendingMessages.ts:41-47` · type · ×0 files · ×0 uses

```ts
export type PendingSources
```

What the list derives from: the session's runs, the user messages' texts by id and its turn items.

<a id="interface-pendingMessages"></a>

**`pendingMessages`** · `packages/harness-bridge/src/t3/pendingMessages.ts:51-67` · function · ×0 files · ×0 uses

```ts
export async function pendingMessages(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<PendingMessage[]>
```
