# `src/frontend/features/mobile/chat/ChatConversation.tsx`

A saved chat on the phone: its messages, the message field and the choice of model.

Consumes:
- The chat session state, which loads, sends and saves
- The phone thread view's message and tool-call pieces, so chats and agent threads look alike
- The user setting that remembers the last used model

Provides:
- Follows new text while the reader is at the bottom and leaves the view alone when scrolled up

State:
- A model picked here, in component state; it becomes the remembered last model only on send

Facts:
- While a reply streams only Stop is available: chats cannot be steered or take follow-ups
- Attachments of earlier messages show as name labels only
- An answer's reasoning is not split off: its `<thought>` block shows as answer text, tags included

## Directory

- [`src/frontend/features/mobile/chat/`](../chat.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../MobileComposer.tsx.md)
- [`src/frontend/features/mobile/chat/ChatModelPicker.tsx`](ChatModelPicker.tsx.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](useChatSession.ts.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../thread/transcriptParts.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/m/chat/page.tsx`](../../../app/m/chat/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatConversation`](#interface-ChatConversation) | function | ×1 | ×1 |  | `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` |

<a id="interface-ChatConversation"></a>

**`ChatConversation`** · `src/frontend/features/mobile/chat/ChatConversation.tsx:82-114` · function · ×1 files · ×1 uses

```tsx
export function ChatConversation({ session }: { session: ChatSession })
```
