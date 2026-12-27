# `src/frontend/features/mobile/chat/newChat.ts`

Starts a new chat on the phone: saves it empty and leaves its first message for the chat screen to send.

Consumes:
- The data layer's chat save
- The phone composer's drafts, where the first message waits

Provides:
- A saved, listed chat that can be reopened whatever happens to the first reply
- The model for the chat screen to send the first message with, handed out once
- A chat title from the first line of the first message

State:
- The first model per new chat in a module-level map, lost on a page reload

Facts:
- The file name ends in the start of the chat id so two chats of the same title stay apart

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/features/mobile/drafts.ts`](../drafts.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../../lib/domain/historyFile.ts.md)

## Imported by

- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](ChatConversation.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`beginChat`](#interface-beginChat) | function | ×1 | ×1 | Save an empty chat titled after `first` and leave `first` to its screen; resolves its history file. | `src/frontend/features/mobile/chat/newChat.ts:22-32` |
| [`chatDraftKey`](#interface-chatDraftKey) | constant | ×1 | ×2 |  | `src/frontend/features/mobile/chat/newChat.ts:11` |
| [`chatTitleOf`](#interface-chatTitleOf) | function | ×1 | ×1 | The chat's title from its first message: the first line, cut at a word. | `src/frontend/features/mobile/chat/newChat.ts:14-19` |
| [`takeFirstModel`](#interface-takeFirstModel) | function | ×1 | ×1 | The model to send the chat's draft on by itself, once: only a chat just begun has one. | `src/frontend/features/mobile/chat/newChat.ts:35-39` |

<a id="interface-beginChat"></a>

**`beginChat`** · `src/frontend/features/mobile/chat/newChat.ts:22-32` · function · ×1 files · ×1 uses

```ts
export async function beginChat(first: DraftMessage, model: string, projectSlug: string | null): Promise<string>
```

Save an empty chat titled after `first` and leave `first` to its screen; resolves its history file.

<a id="interface-chatDraftKey"></a>

**`chatDraftKey`** · `src/frontend/features/mobile/chat/newChat.ts:11` · constant · ×1 files · ×2 uses

```ts
export const chatDraftKey
```

<a id="interface-chatTitleOf"></a>

**`chatTitleOf`** · `src/frontend/features/mobile/chat/newChat.ts:14-19` · function · ×1 files · ×1 uses

```ts
export function chatTitleOf(text: string): string
```

The chat's title from its first message: the first line, cut at a word.

<a id="interface-takeFirstModel"></a>

**`takeFirstModel`** · `src/frontend/features/mobile/chat/newChat.ts:35-39` · function · ×1 files · ×1 uses

```ts
export function takeFirstModel(historyFile: string): string | undefined
```

The model to send the chat's draft on by itself, once: only a chat just begun has one.
