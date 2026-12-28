# `src/frontend/features/chat/chatStore.ts`

Holds one tab's chat messages and usage, and streams the model's reply into them.

The state lives outside React so a streamed reply updates it without a component in between. A sender appends a question with its empty answer and gets a handle for that pair, to stream the reply into it or take it out again.

Consumes:
- The shared chat turn code that builds the history and reads the reply stream

Provides:
- Messages, streaming flag and usage that views subscribe to
- Synchronous updates: a read right after sees them
- A streamed reply that can be cancelled; keeping it to one at a time is up to the caller
- A cancelled or failed answer is handed to the sender's callback like a completed one, so it can be saved

Invariants:
- A stream writes its answer only while that answer is still the chat's last message, so a reset, another loaded chat or a removed pair drops it; its usage is written in any case

State:
- Messages, usage and streaming flag in memory per store; saving is done elsewhere

Facts:
- Images sent with a request are switched inactive afterwards
- Answer text is paced for display; tool and usage events land as they arrive

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/tokenPacer.ts`](tokenPacer.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](ContextUsage.tsx.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatStore`](#interface-ChatStore) | interface | ×5 | ×5 |  | `src/frontend/features/chat/chatStore.ts:23-29` |
| [`AppendedPair`](#interface-AppendedPair) | interface | ×1 | ×1 | A question appended to the chat together with its still empty answer. | `src/frontend/features/chat/chatStore.ts:12-21` |
| [`ChatStreamCompletion`](#interface-ChatStreamCompletion) | interface | ×1 | ×1 |  | `src/frontend/features/chat/chatStore.ts:9` |
| [`createChatStore`](#interface-createChatStore) | function | ×1 | ×1 |  | `src/frontend/features/chat/chatStore.ts:39-118` |
| [`messagesBefore`](#interface-messagesBefore) | function | ×1 | ×2 | `messages` before the pair whose question is `user`; null when `user` is not there. | `src/frontend/features/chat/chatStore.ts:32-35` |
| [`ChatState`](#interface-ChatState) | interface | ×0 | ×0 |  | `src/frontend/features/chat/chatStore.ts:8` |

<a id="interface-ChatStore"></a>

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:23-29` · interface · ×5 files · ×5 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

<a id="interface-AppendedPair"></a>

**`AppendedPair`** · `src/frontend/features/chat/chatStore.ts:12-21` · interface · ×1 files · ×1 uses

```ts
export interface AppendedPair
```

A question appended to the chat together with its still empty answer.

<a id="interface-ChatStreamCompletion"></a>

**`ChatStreamCompletion`** · `src/frontend/features/chat/chatStore.ts:9` · interface · ×1 files · ×1 uses

```ts
export interface ChatStreamCompletion
```

<a id="interface-createChatStore"></a>

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:39-118` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

<a id="interface-messagesBefore"></a>

**`messagesBefore`** · `src/frontend/features/chat/chatStore.ts:32-35` · function · ×1 files · ×2 uses

```ts
export function messagesBefore(messages: Message[], user: Message): Message[] | null
```

`messages` before the pair whose question is `user`; null when `user` is not there.

<a id="interface-ChatState"></a>

**`ChatState`** · `src/frontend/features/chat/chatStore.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface ChatState
```
