# `src/frontend/features/mobile/chat/useChatSession.ts`

Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange.

It shares the desktop chat's streaming code and history file, so a conversation can continue on either device. Every reply that ends is saved together with its question, whether it completed, was stopped or failed. The history is read again before each message is sent, so the model answers on turns another device added.

Consumes:
- The chat's history file with its revision, through the backend
- The shared chat turn code, which streams the answer and saves over turns stored meanwhile
- The desktop chat's attachment rules: parsing files, building the request, marking images as sent

Provides:
- Rejects a send while the history is not loaded, an earlier send is being prepared or a reply is streaming
- Rejects a send without a request to the model when the history cannot be read again
- Leaving the screen aborts the reply and still saves what arrived; leaving before the request goes out sends nothing and rejects, so the message returns to the draft
- A chat opened again is read only after its pending turn was saved or its save failed
- A turn whose save failed stays on screen and goes out with the next save while the screen is mounted

Invariants:
- A sending flag, set before the first wait and cleared when preparation fails or the reply ends, is what refuses a second send
- Saves run one after another, and a save's messages are built when it starts: each needs the messages and revision the one before it answered
- The read before a send replaces the base while a save may run, so saved turns are removed from the unsaved ones by identity, not by count
- A read is repeated when a save answered while it ran, so an older read never replaces what that save stored
- A caller must remount it to show another chat: a changed history file is read, but the old chat stays, and can be sent to, until the answer comes

State:
- The chat as last read or saved (messages and revision) and the turns it does not hold yet, in refs; the shown messages are the two joined
- Names of images a completed reply answered to, in a ref, applied whenever messages are joined, so later requests and saves do not carry them as active
- The pending turn of each chat, in a module map that outlives the screen
- Title, project and usage in component state; the history file is the lasting copy

Facts:
- A new turn can be sent while the save before it still runs; that save's answer then changes the messages in front of the streaming reply
- The read before a send does not wait for a running save
- A read drops an unsaved turn that the history already holds: its save landed although the answer was lost, and keeping it would send it twice
- Files are uploaded one after another
- A history without a chat id gets one from crypto.randomUUID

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
| [`ChatSession`](#interface-ChatSession) | interface | ×1 | ×2 |  | `src/frontend/features/mobile/chat/useChatSession.ts:35-47` |
| [`useChatSession`](#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:82-206` |

<a id="interface-ChatSession"></a>

**`ChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:35-47` · interface · ×1 files · ×2 uses

```ts
export interface ChatSession
```

<a id="interface-useChatSession"></a>

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:82-206` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
