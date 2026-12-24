# `src/frontend/features/mobile/chat/useChatSession.ts`

Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange.

It shares the desktop chat's streaming code and history file, so a conversation can continue on either device. Every reply that ends is saved together with its question, whether it completed, was stopped or failed.

Consumes:
- The chat's history file through the backend
- The shared chat turn code, which sends the prior messages and streams the answer

Provides:
- Rejects a send while the history is unread or a reply is streaming
- Leaving the screen aborts the reply and still saves what arrived

Invariants:
- The stream's abort handle is set before the first wait; it is what refuses a second send
- A caller must remount it to show another chat: a changed history file is read, but the old chat stays, and can be sent to, until the answer comes

State:
- Messages, title, project and usage in component state; the history file is the lasting copy

Facts:
- Sends carry text only, no images
- Each save writes the messages read at mount plus this device's turns, so turns the desktop added meanwhile are not merged in
- A history without a chat id gets one from crypto.randomUUID, which the root layout supplies where an insecure context lacks it

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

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
| [`ChatSession`](#interface-ChatSession) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:23-34` |
| [`useChatSession`](#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:53-110` |

<a id="interface-ChatSession"></a>

**`ChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:23-34` · interface · ×1 files · ×1 uses

```ts
export interface ChatSession
```

<a id="interface-useChatSession"></a>

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:53-110` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
