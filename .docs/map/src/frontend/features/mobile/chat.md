# `src/frontend/features/mobile/chat`

Saved chats on the phone: read a conversation, continue it and choose the model that answers.

Chats here are plain question and answer with a model, apart from the phone's agent threads, whose message display they reuse. They share the desktop chat's streaming code and history file, so a conversation can continue on either device.

`useChatSession.ts` reads the history file once, streams one reply at a time and saves each exchange once its reply has ended, also when the reply was stopped, failed or the user went to another screen of the app; closing or reloading the page before that loses the exchange. `ChatConversation.tsx` shows the messages and the text field, and remembers the picked model once a message is sent. When another device continued the chat in the meantime, a save adds the phone's turns after the stored ones and the phone then shows them all; until a save the phone does not notice them. A failed save is shown, and its turns go out with the next one.

## Where to change

- Send images or other attachments from the phone: `src/frontend/features/mobile/chat/ChatConversation.tsx`, `src/frontend/features/mobile/chat/useChatSession.ts`
- Show turns made on another device before the phone saves: `src/frontend/features/mobile/chat/useChatSession.ts`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`ChatConversation.tsx`](chat/ChatConversation.tsx.md) | A saved chat on the phone: its messages, the message field and the choice of model. |
| [`ChatModelPicker.tsx`](chat/ChatModelPicker.tsx.md)   | Lets the phone user choose which model answers a chat, grouped by provider. |
| [`useChatSession.ts`](chat/useChatSession.ts.md)       | Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange. |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/m/chat/`](../../app/m/chat.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatConversation`](chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` |
| [`useChatSession`](chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:53-110` |

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:53-110` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
