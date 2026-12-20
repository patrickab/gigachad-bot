# `src/frontend/features/chat/ChatPreview.tsx`

Read-only preview of a chat in the picker: its last turns read from its history file, cached per file version.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](../../lib/domain/pairs.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](ChatPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatPreview`](#interface-ChatPreview) | function | ×1 | ×1 | A picker preview of a chat that need not be open: its last turns read from its history, shown like its tab, read-only. | `src/frontend/features/chat/ChatPreview.tsx:45-57` |
| [`prefetchChatPreviews`](#interface-prefetchChatPreviews) | function | ×1 | ×1 | Read the previews of the first `count` of `chats` (newest first) ahead, while the browser idles. | `src/frontend/features/chat/ChatPreview.tsx:34-42` |

<a id="interface-ChatPreview"></a>

**`ChatPreview`** · `src/frontend/features/chat/ChatPreview.tsx:45-57` · function · ×1 files · ×1 uses

```tsx
export function ChatPreview({ chat }: { chat: ChatListing })
```

A picker preview of a chat that need not be open: its last turns read from its history, shown like its tab, read-only.

<a id="interface-prefetchChatPreviews"></a>

**`prefetchChatPreviews`** · `src/frontend/features/chat/ChatPreview.tsx:34-42` · function · ×1 files · ×1 uses

```tsx
export function prefetchChatPreviews(chats: readonly ChatListing[], count = 8): () => void
```

Read the previews of the first `count` of `chats` (newest first) ahead, while the browser idles.
