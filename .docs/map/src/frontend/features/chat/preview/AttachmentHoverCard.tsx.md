# `src/frontend/features/chat/preview/AttachmentHoverCard.tsx`

Hover card previewing an attachment above its chip or history entry, sized against the composer and viewport.

## Directory

- [`src/frontend/features/chat/preview/`](../preview.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/AttachmentChip.tsx`](../composer/AttachmentChip.tsx.md)
- [`src/frontend/features/chat/composer/TextChip.tsx`](../composer/TextChip.tsx.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](../messages/MessageAttachments.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAttachmentHoverCard`](#interface-useAttachmentHoverCard) | function | ×3 | ×3 | Peek at an attachment: hovering or focusing the anchor shows a scrollable preview card centered above it after a short… | `src/frontend/features/chat/preview/AttachmentHoverCard.tsx:100-146` |

<a id="interface-useAttachmentHoverCard"></a>

**`useAttachmentHoverCard`** · `src/frontend/features/chat/preview/AttachmentHoverCard.tsx:100-146` · function · ×3 files · ×3 uses

```tsx
export function useAttachmentHoverCard(attachment: Attachment, text?: string)
```

Peek at an attachment: hovering or focusing the anchor shows a scrollable preview card centered above it after a short delay.

- The card stays open while the pointer is on it, so it can be scrolled
- Spread `anchorProps` on the element that opens the full preview, render `card` anywhere
