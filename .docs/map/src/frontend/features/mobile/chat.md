# `src/frontend/features/mobile/chat`

Saved chats on the phone: begin one, read the conversation, continue it with text and files, and choose the model.

Chats here are plain question and answer with a model, apart from the phone's agent threads, whose message display they reuse. They share the desktop chat's streaming code and history file, so a conversation can continue on either device.

`newChat.ts` saves a new chat empty and leaves its first message as the chat's draft, which the chat screen sends once it is loaded. `useChatSession.ts` reads the history file when the chat opens and again before each message is sent, uploads a message's files, streams one reply at a time and saves each exchange once its reply has ended, also when the reply was stopped, failed or the user went to another screen of the app; a chat opened again waits for that save. `ChatConversation.tsx` shows the messages and the text field, and remembers the used model once a message is sent. When another device continued the chat in the meantime, the next message is answered on those turns and the screen shows them; a save adds the phone's turns after the stored ones. A message is not sent when the chat cannot be read. A failed save is shown, and its turns go out with the next one while the screen stays open.

## Where to change

- Change how attachments are uploaded and sent from a phone chat: `src/frontend/features/mobile/chat/useChatSession.ts`
- Change when turns made on another device appear: `src/frontend/features/mobile/chat/useChatSession.ts`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`ChatConversation.tsx`](chat/ChatConversation.tsx.md) | A saved chat on the phone: its messages, the message field and the choice of model. |
| [`ChatModelPicker.tsx`](chat/ChatModelPicker.tsx.md)   | Lets the phone user choose which model answers a chat, grouped by provider. |
| [`newChat.ts`](chat/newChat.ts.md)                     | Beginning a chat on the phone: its history file is saved empty first, so it is listed and reopens whatever happens to… |
| [`useChatSession.ts`](chat/useChatSession.ts.md)       | Runs one saved chat on the phone: reads its history, streams a reply at a time and saves each exchange. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/m/chat/`](../../app/m/chat.md)
- [`src/frontend/features/mobile/new/`](new.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatConversation`](chat/ChatConversation.tsx.md#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:154-203` |
| [`ChatModelPicker`](chat/ChatModelPicker.tsx.md#interface-ChatModelPicker) | function | ×1 | ×1 | `catalog` is undefined while it loads. | `src/frontend/features/mobile/chat/ChatModelPicker.tsx:21-31` |
| [`beginChat`](chat/newChat.ts.md#interface-beginChat) | function | ×1 | ×1 | Save an empty chat titled after `first` and leave `first` to its screen; resolves its history file. | `src/frontend/features/mobile/chat/newChat.ts:22-32` |
| [`chatTitleOf`](chat/newChat.ts.md#interface-chatTitleOf) | function | ×1 | ×1 | The chat's title from its first message: the first line, cut at a word. | `src/frontend/features/mobile/chat/newChat.ts:14-19` |
| [`servedModel`](chat/ChatModelPicker.tsx.md#interface-servedModel) | function | ×1 | ×1 | `model` while the catalog loads or when it serves it, else null: a remembered model may be gone. | `src/frontend/features/mobile/chat/ChatModelPicker.tsx:15-18` |
| [`useChatSession`](chat/useChatSession.ts.md#interface-useChatSession) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/useChatSession.ts:82-206` |

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:154-203` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```

**`ChatModelPicker`** · `src/frontend/features/mobile/chat/ChatModelPicker.tsx:21-31` · function · ×1 files · ×1 uses

```tsx
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
})
```

`catalog` is undefined while it loads.

**`beginChat`** · `src/frontend/features/mobile/chat/newChat.ts:22-32` · function · ×1 files · ×1 uses

```ts
export async function beginChat(first: DraftMessage, model: string, projectSlug: string | null): Promise<string>
```

Save an empty chat titled after `first` and leave `first` to its screen; resolves its history file.

**`chatTitleOf`** · `src/frontend/features/mobile/chat/newChat.ts:14-19` · function · ×1 files · ×1 uses

```ts
export function chatTitleOf(text: string): string
```

The chat's title from its first message: the first line, cut at a word.

**`servedModel`** · `src/frontend/features/mobile/chat/ChatModelPicker.tsx:15-18` · function · ×1 files · ×1 uses

```tsx
export function servedModel(catalog: ModelsResponse | undefined, model: string | null): string | null
```

`model` while the catalog loads or when it serves it, else null: a remembered model may be gone.

**`useChatSession`** · `src/frontend/features/mobile/chat/useChatSession.ts:82-206` · function · ×1 files · ×1 uses

```ts
export function useChatSession(historyFile: string): ChatSession
```
