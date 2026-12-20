# `src/frontend/lib/chatTurn.ts`

The UI-free half of a chat turn, shared by the desktop chat (`features/chat/chatStore.ts`) and the phone's chat session…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](toolCalls.ts.md)
- [`src/frontend/lib/utils.ts`](utils.ts.md)

## Imported by

- [`src/frontend/features/chat/chatStore.ts`](../features/chat/chatStore.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../features/mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`buildHistory`](#interface-buildHistory) | function | ×2 | ×2 | The prior messages as the model reads them: hidden attachment text before user turns, mind map output after assistant… | `src/frontend/lib/chatTurn.ts:28-38` |
| [`streamChatReply`](#interface-streamChatReply) | function | ×2 | ×2 | Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`). | `src/frontend/lib/chatTurn.ts:72-134` |
| [`ChatHistoryEntry`](#interface-ChatHistoryEntry) | type | ×0 | ×0 |  | `src/frontend/lib/chatTurn.ts:16` |
| [`ChatReplyHandlers`](#interface-ChatReplyHandlers) | interface | ×0 | ×0 |  | `src/frontend/lib/chatTurn.ts:49-57` |
| [`ReplyTextSink`](#interface-ReplyTextSink) | interface | ×0 | ×0 | Takes the reply's text as it streams; the desktop paces it, by default it lands at once. | `src/frontend/lib/chatTurn.ts:41-47` |

<a id="interface-buildHistory"></a>

**`buildHistory`** · `src/frontend/lib/chatTurn.ts:28-38` · function · ×2 files · ×2 uses

```ts
export function buildHistory(messages: Message[]): ChatHistoryEntry[]
```

The prior messages as the model reads them: hidden attachment text before user turns, mind map output after assistant turns.

<a id="interface-streamChatReply"></a>

**`streamChatReply`** · `src/frontend/lib/chatTurn.ts:72-134` · function · ×2 files · ×2 uses

```ts
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean>
```

Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`).

- An abort keeps what streamed; an error event or a transport failure is appended to the answer as its last text

<a id="interface-ChatHistoryEntry"></a>

**`ChatHistoryEntry`** · `src/frontend/lib/chatTurn.ts:16` · type · ×0 files · ×0 uses

```ts
export type ChatHistoryEntry
```

<a id="interface-ChatReplyHandlers"></a>

**`ChatReplyHandlers`** · `src/frontend/lib/chatTurn.ts:49-57` · interface · ×0 files · ×0 uses

```ts
export interface ChatReplyHandlers
```

<a id="interface-ReplyTextSink"></a>

**`ReplyTextSink`** · `src/frontend/lib/chatTurn.ts:41-47` · interface · ×0 files · ×0 uses

```ts
export interface ReplyTextSink
```

Takes the reply's text as it streams; the desktop paces it, by default it lands at once.
