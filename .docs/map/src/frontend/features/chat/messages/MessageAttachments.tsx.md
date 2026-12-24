# `src/frontend/features/chat/messages/MessageAttachments.tsx`

Shows the attachments of a sent message as image tiles and file chips that open a preview.

Consumes:
- Attachment records with their active state

Provides:
- Clickable attachments with a hover preview; those out of context are faded

Facts:
- An image whose file is gone shows the shared missing state, and its tile stays clickable
- The hover card is rendered beside the button, not inside: React events bubble through portals, so a press in the card would reach the button

## Directory

- [`src/frontend/features/chat/messages/`](../messages.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../attachments.ts.md)
- [`src/frontend/features/chat/preview/AttachmentHoverCard.tsx`](../preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentView.tsx`](../preview/AttachmentView.tsx.md)
- [`src/frontend/features/chat/useAttachmentLabel.ts`](../useAttachmentLabel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](../ChatPair.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](ChatMessage.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageAttachments`](#interface-MessageAttachments) | constant | ×3 | ×3 |  | `src/frontend/features/chat/messages/MessageAttachments.tsx:90` |

<a id="interface-MessageAttachments"></a>

**`MessageAttachments`** · `src/frontend/features/chat/messages/MessageAttachments.tsx:90` · constant · ×3 files · ×3 uses

```tsx
export const MessageAttachments
```
