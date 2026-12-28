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
| [`NeovimAttachment.tsx`](preview/NeovimAttachment.tsx.md)       | A text attachment edited in Neovim, stored through the preview's `onContentChange`. |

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
| [`AttachmentPreview`](preview/AttachmentPreview.tsx.md#interface-AttachmentPreview) | function | ×3 | ×3 | Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment. | `src/frontend/features/conversation/preview/AttachmentPreview.tsx:73-81` |
| [`useAttachmentHoverCard`](preview/AttachmentHoverCard.tsx.md#interface-useAttachmentHoverCard) | function | ×3 | ×3 | A preview card above the hovered or focused anchor: spread `anchorProps` on the anchor, render `card` anywhere. | `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx:99-145` |
| [`AttachmentIcon`](preview/AttachmentView.tsx.md#interface-AttachmentIcon) | function | ×2 | ×2 | `size` is the Tailwind height and width pair; `genericMuted` mutes the `generic` icon. | `src/frontend/features/conversation/preview/AttachmentView.tsx:33-39` |

**`AttachmentPreview`** · `src/frontend/features/conversation/preview/AttachmentPreview.tsx:73-81` · function · ×3 files · ×3 uses

```tsx
export function AttachmentPreview({ attachment, onClose, onContentChange }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
})
```

Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment.

**`useAttachmentHoverCard`** · `src/frontend/features/conversation/preview/AttachmentHoverCard.tsx:99-145` · function · ×3 files · ×3 uses

```tsx
export function useAttachmentHoverCard(attachment: Attachment, text?: string)
```

A preview card above the hovered or focused anchor: spread `anchorProps` on the anchor, render `card` anywhere.

**`AttachmentIcon`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:33-39` · function · ×2 files · ×2 uses

```tsx
export function AttachmentIcon({ mime, generic, size, genericMuted = true }: { mime: string; generic: LucideIcon; size: string; genericMuted?: boolean })
```

`size` is the Tailwind height and width pair; `genericMuted` mutes the `generic` icon.
