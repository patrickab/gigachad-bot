# `src/frontend/features/chat/ChatPreview.tsx`

Shows the last turns of a saved chat read-only, as the preview inside the chat picker.

Consumes:
- A chat's history file and its last change time

Provides:
- A read-only rendering of a chat that need not be open
- A failed read shown with its reason and a retry, as controls of the picker's preview
- Reading ahead of the newest chats' previews while the browser idles
- Tells the picker around it once the turns are read, for its performance record

State:
- A module-level cache of the last turns per chat, valid for one file version; it is never pruned

Facts:
- Only the last six turns are kept and rendered
- A failed read is removed from the cache, so the next look tries again

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/pairs.ts`](../../lib/domain/pairs.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](ChatPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatPreview`](#interface-ChatPreview) | function | ×1 | ×1 |  | `src/frontend/features/chat/ChatPreview.tsx:45-59` |
| [`prefetchChatPreviews`](#interface-prefetchChatPreviews) | function | ×1 | ×1 | Read the previews of the first `count` chats ahead, while the browser idles. | `src/frontend/features/chat/ChatPreview.tsx:35-43` |

<a id="interface-ChatPreview"></a>

**`ChatPreview`** · `src/frontend/features/chat/ChatPreview.tsx:45-59` · function · ×1 files · ×1 uses

```tsx
export function ChatPreview({ chat }: { chat: ChatListing })
```

<a id="interface-prefetchChatPreviews"></a>

**`prefetchChatPreviews`** · `src/frontend/features/chat/ChatPreview.tsx:35-43` · function · ×1 files · ×1 uses

```tsx
export function prefetchChatPreviews(chats: readonly ChatListing[], count = 8): () => void
```

Read the previews of the first `count` chats ahead, while the browser idles.
