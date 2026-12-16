# `src/frontend/features/chat/chatStore.ts`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/chat/toolCalls.ts`](toolCalls.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/backend/streaming.ts`](../../lib/backend/streaming.ts.md)
- [`src/frontend/lib/backend/tokenPacer.ts`](../../lib/backend/tokenPacer.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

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
| [`ChatStore`](#interface-ChatStore) | interface | ×5 | ×5 |  | `src/frontend/features/chat/chatStore.ts:13-24` |
| [`ChatStreamCompletion`](#interface-ChatStreamCompletion) | interface | ×1 | ×1 |  | `src/frontend/features/chat/chatStore.ts:11` |
| [`createChatStore`](#interface-createChatStore) | function | ×1 | ×1 | A chat's messages and usage, and the one assistant reply streaming into them at a time. | `src/frontend/features/chat/chatStore.ts:53-164` |
| [`withoutPairs`](#interface-withoutPairs) | function | ×1 | ×2 | `messages` without the pair whose question is `user` (`"pair"`), or without it and every later one (`"end"`); null when… | `src/frontend/features/chat/chatStore.ts:42-48` |
| [`ChatState`](#interface-ChatState) | interface | ×0 | ×0 |  | `src/frontend/features/chat/chatStore.ts:10` |

<a id="interface-ChatStore"></a>

**`ChatStore`** · `src/frontend/features/chat/chatStore.ts:13-24` · interface · ×5 files · ×5 uses

```ts
export interface ChatStore extends Pick<Store<ChatState>, "get" | "subscribe">
```

<a id="interface-ChatStreamCompletion"></a>

**`ChatStreamCompletion`** · `src/frontend/features/chat/chatStore.ts:11` · interface · ×1 files · ×1 uses

```ts
export interface ChatStreamCompletion
```

<a id="interface-createChatStore"></a>

**`createChatStore`** · `src/frontend/features/chat/chatStore.ts:53-164` · function · ×1 files · ×1 uses

```ts
export function createChatStore(): ChatStore
```

A chat's messages and usage, and the one assistant reply streaming into them at a time.

<a id="interface-withoutPairs"></a>

**`withoutPairs`** · `src/frontend/features/chat/chatStore.ts:42-48` · function · ×1 files · ×2 uses

```ts
export function withoutPairs(messages: Message[], user: Message, through: "pair" | "end"): Message[] | null
```

`messages` without the pair whose question is `user` (`"pair"`), or without it and every later one (`"end"`); null when `user` is not there.

<a id="interface-ChatState"></a>

**`ChatState`** · `src/frontend/features/chat/chatStore.ts:10` · interface · ×0 files · ×0 uses

```ts
export interface ChatState
```
