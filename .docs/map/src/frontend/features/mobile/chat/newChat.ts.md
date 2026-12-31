# `src/frontend/features/mobile/chat/newChat.ts`

Starts a new chat on the phone: saves it empty and leaves its first message for the chat screen to send

Consumes:
- The data layer's chat save
- The phone composer's drafts, where the first message and its model wait to be sent on open

Provides:
- A saved, listed chat that can be reopened whatever happens to the first reply
- A chat title from the first line of the first message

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
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](../sessions/SessionActions.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`chatDraftKey`](#interface-chatDraftKey) | constant | ×2 | ×3 |  | `src/frontend/features/mobile/chat/newChat.ts:9` |
| [`beginChat`](#interface-beginChat) | function | ×1 | ×1 | Resolves the history file of the new chat. | `src/frontend/features/mobile/chat/newChat.ts:20-30` |
| [`chatTitleOf`](#interface-chatTitleOf) | function | ×1 | ×1 | The first line of the chat's first message, cut at a word. | `src/frontend/features/mobile/chat/newChat.ts:12-17` |

<a id="interface-chatDraftKey"></a>

**`chatDraftKey`** · `src/frontend/features/mobile/chat/newChat.ts:9` · constant · ×2 files · ×3 uses

```ts
export const chatDraftKey
```

<a id="interface-beginChat"></a>

**`beginChat`** · `src/frontend/features/mobile/chat/newChat.ts:20-30` · function · ×1 files · ×1 uses

```ts
export async function beginChat(first: DraftMessage, model: string, projectSlug: string | null): Promise<string>
```

Resolves the history file of the new chat.

<a id="interface-chatTitleOf"></a>

**`chatTitleOf`** · `src/frontend/features/mobile/chat/newChat.ts:12-17` · function · ×1 files · ×1 uses

```ts
export function chatTitleOf(text: string): string
```

The first line of the chat's first message, cut at a word.
