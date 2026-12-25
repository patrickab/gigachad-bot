# `src/frontend/features/conversation/MessageAttachments.tsx`

Draws the attachments of a message as small image tiles and file chips, each opening a preview.

Used for chat messages and for the images of an agent thread's prompts and tool results.

Consumes:
- Attachment records with URL, type and optional `thumbUrl`
- Locally kept uploads, preferred over the backend URL

Provides:
- 80 px image tiles and file chips with a hover preview
- The shared missing state for an image whose bytes are gone

Facts:
- A tile loads `thumbUrl` when set, else the full image; no code in `features/`, `lib/` or `components/` was found that sets `thumbUrl`
- Tile images load lazily

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../components/content/MissingFile.tsx.md)
- [`src/frontend/features/conversation/attachments.ts`](attachments.ts.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](preview/AttachmentView.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](useAttachmentLabel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](../chat/ChatPair.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageAttachments`](#interface-MessageAttachments) | constant | ×3 | ×3 |  | `src/frontend/features/conversation/MessageAttachments.tsx:90` |

<a id="interface-MessageAttachments"></a>

**`MessageAttachments`** · `src/frontend/features/conversation/MessageAttachments.tsx:90` · constant · ×3 files · ×3 uses

```tsx
export const MessageAttachments
```
