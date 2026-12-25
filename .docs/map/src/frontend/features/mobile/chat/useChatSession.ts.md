# `src/frontend/features/mobile/chat/useChatSession.ts`

Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange.

It shares the desktop chat's streaming code and history file, so a conversation can continue on either device. Every reply that ends is saved together with its question, whether it completed, was stopped or failed. Turns another device stored since the phone read the chat are kept, and shown once the phone's save answers.

Consumes:
- The chat's history file with its revision, through the backend
- The shared chat turn code, which sends the prior messages, streams the answer and saves over turns stored meanwhile

Provides:
- Rejects a send while the history is unread or a reply is streaming
- Leaving the screen aborts the reply and still saves what arrived
- A turn whose save failed stays on screen and goes out with the next save

Invariants:
- The stream's abort handle is set before the first wait; it is what refuses a second send
- Saves run one after another: each needs the messages and revision the one before it answered
- A caller must remount it to show another chat: a changed history file is read, but the old chat stays, and can be sent to, until the answer comes

State:
- The chat as last read or saved (messages and revision) and the turns it does not hold yet, in refs; the shown messages are the two joined
- Title, project and usage in component state; the history file is the lasting copy

Facts:
- A new turn can be sent while the save before it still runs; that save's answer then changes the messages in front of the streaming reply
- Sends carry text only, no images
- Turns stored elsewhere are noticed only when the phone saves, so the model answers a turn without having read them
- A history without a chat id gets one from crypto.randomUUID, which the root layout supplies where an insecure context lacks it

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/attachments.ts`](../../chat/attachments.ts.md)
- [`src/frontend/features/mobile/composerFiles.ts`](../composerFiles.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/chat/page.tsx`](../../../app/m/chat/page.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](ChatConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatSession`](#interface-ChatSession) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:26-38` |
| [`useChatSession`](#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:61-139` |

<a id="interface-ChatSession"></a>

**`ChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:26-38` · interface · ×1 files · ×1 uses

```ts
export interface ChatSession
```

<a id="interface-useChatSession"></a>

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:61-139` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
