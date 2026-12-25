# `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`

The peek card shown when hovering an attachment: a small scrollable preview above it.

Used by the chips above the message box, by attachments in sent messages and by staged text.

Consumes:
- An attachment, or plain text to show instead
- The message box (marked `data-composer`) of the attachment's own tab (`.workspace-tab`), whose size sets the card's width and height budget; outside a tab, the first message box of the page

Provides:
- Properties for the hovered element and the card to render

Facts:
- Hidden tabs stay mounted, so a page-wide search for the message box can find one that is zero wide
- Without a message box, or with one of no width, the card takes a fixed default width
- The card is rendered into the page's body, but React events still bubble to where it is placed: do not put it inside the button
- A short delay before hiding lets the pointer move onto the card to scroll it
- Space for the scrollbar is always reserved, so content laid out at the measured width never overflows sideways
- An image or PDF page that would be too tall narrows the card; too little room above the anchor makes it scroll instead

## Directory

- [`src/frontend/features/conversation/preview/`](../preview.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/conversation/MessageAttachments.tsx`](../MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](../composer/AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/composer/TextChip.tsx`](../composer/TextChip.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAttachmentHoverCard`](#interface-useAttachmentHoverCard) | function | ×3 | ×3 | Peek at an attachment: hovering or focusing the anchor shows a scrollable preview card centered above it after a short… | `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx:108-154` |

<a id="interface-useAttachmentHoverCard"></a>

**`useAttachmentHoverCard`** · `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx:108-154` · function · ×3 files · ×3 uses

```tsx
export function useAttachmentHoverCard(attachment: Attachment, text?: string)
```

Peek at an attachment: hovering or focusing the anchor shows a scrollable preview card centered above it after a short delay.

- The card stays open while the pointer is on it, so it can be scrolled
- Spread `anchorProps` on the element that opens the full preview, render `card` anywhere
