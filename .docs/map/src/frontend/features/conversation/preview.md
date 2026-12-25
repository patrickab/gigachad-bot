# `src/frontend/features/conversation/preview`

?

## Parent

- [`src/frontend/features/conversation/`](../conversation.md)

## Contents

| Name                                                            | Description |
| --------------------------------------------------------------- | --- |
| [`AttachmentHoverCard.tsx`](preview/AttachmentHoverCard.tsx.md) | The peek card shown when hovering an attachment: a small scrollable preview above it. |
| [`AttachmentPreview.tsx`](preview/AttachmentPreview.tsx.md)     | Opens the full preview of an attachment: images in a floating window, PDFs and text in the tab's file panel. |
| [`AttachmentView.tsx`](preview/AttachmentView.tsx.md)           | The ways an attachment can be drawn: its icon, its text as formatted markdown, or the image, video or PDF itself. |
| [`NeovimAttachment.tsx`](preview/NeovimAttachment.tsx.md)       | Opens a text attachment of a chat in Neovim, saving through the chat and closing on `:q`. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/conversation/`](../conversation.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/features/chat/`](../chat.md)
- [`src/frontend/features/conversation/`](../conversation.md)
- [`src/frontend/features/conversation/composer/`](composer.md)
- [`src/frontend/features/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachmentPreview`](preview/AttachmentPreview.tsx.md#interface-AttachmentPreview) | function | ×3 | ×3 | Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel. | `src/frontend/features/conversation/preview/AttachmentPreview.tsx:97-105` |
| [`useAttachmentHoverCard`](preview/AttachmentHoverCard.tsx.md#interface-useAttachmentHoverCard) | function | ×3 | ×3 | Peek at an attachment: hovering or focusing the anchor shows a scrollable preview card centered above it after a short… | `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx:108-154` |
| [`AttachmentIcon`](preview/AttachmentView.tsx.md#interface-AttachmentIcon) | function | ×2 | ×2 | Icon by mime: image, PDF, else `generic`. `size` is the Tailwind height/width pair; text files are muted unless… | `src/frontend/features/conversation/preview/AttachmentView.tsx:35-41` |

**`AttachmentPreview`** · `src/frontend/features/conversation/preview/AttachmentPreview.tsx:97-105` · function · ×3 files · ×3 uses

```tsx
export function AttachmentPreview({ attachment, onClose, onContentChange }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
})
```

Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel.

- PDFs switch between the PDF and its rendered extraction, when MinerU produced one
- Text attachments switch between Neovim (setting on, the default then) and rendered markdown
- `onContentChange` stores edits of text attachments: Neovim `:w`, markdown task-list checkboxes

**`useAttachmentHoverCard`** · `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx:108-154` · function · ×3 files · ×3 uses

```tsx
export function useAttachmentHoverCard(attachment: Attachment, text?: string)
```

Peek at an attachment: hovering or focusing the anchor shows a scrollable preview card centered above it after a short delay.

- The card stays open while the pointer is on it, so it can be scrolled
- Spread `anchorProps` on the element that opens the full preview, render `card` anywhere

**`AttachmentIcon`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:35-41` · function · ×2 files · ×2 uses

```tsx
export function AttachmentIcon({ mime, generic, size, genericMuted = true }: { mime: string; generic: LucideIcon; size: string; genericMuted?: boolean })
```

Icon by mime: image, PDF, else `generic`. `size` is the Tailwind height/width pair; text files are muted unless `genericMuted` is false.
