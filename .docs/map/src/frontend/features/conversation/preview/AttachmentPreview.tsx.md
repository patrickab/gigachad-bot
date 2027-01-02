# `src/frontend/features/conversation/preview/AttachmentPreview.tsx`

Opens the full preview of an attachment: images in a floating window, PDFs and text in the tab's file panel.

Consumes:
- The attachment's URL, MIME type, text content and PDF extraction
- The Neovim setting, to decide whether text attachments open in the editor
- The open editors' save-then-leave rule, for the Neovim buffer

Provides:
- An image at its full size from the attachment's own URL, never from `thumbUrl`
- Arrow keys browse the images handed along, while the tab is in front
- Text and PDF views, with edits stored through `onContentChange`
- Closing the panel or switching its view waits until the Neovim buffer is saved; a refused save keeps the preview

Facts:
- The image window renders into the document body and is hidden when its tab is not active
- The view is fixed when the preview opens: a changed Neovim setting counts for the next preview, as another view here would drop unsaved text

## Directory

- [`src/frontend/features/conversation/preview/`](../preview.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/features/conversation/preview/NeovimAttachment.tsx`](NeovimAttachment.tsx.md)
- [`src/frontend/features/conversation/useAttachmentLabel.ts`](../useAttachmentLabel.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../../editor/openDocuments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../../chat/ChatContainer.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../composer/ChatInput.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachmentPreview`](#interface-AttachmentPreview) | function | ×3 | ×3 | Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment. | `src/frontend/features/conversation/preview/AttachmentPreview.tsx:122-132` |
| [`ImageBrowsing`](#interface-ImageBrowsing) | interface | ×0 | ×0 | The images the preview of one of them browses, in the order the arrow keys walk them. | `src/frontend/features/conversation/preview/AttachmentPreview.tsx:71-74` |

<a id="interface-AttachmentPreview"></a>

**`AttachmentPreview`** · `src/frontend/features/conversation/preview/AttachmentPreview.tsx:122-132` · function · ×3 files · ×3 uses

```tsx
export function AttachmentPreview({ attachment, onClose, onContentChange, browsing }: {
  attachment: Attachment | null
  onClose: () => void
  onContentChange?: ContentChange
  browsing?: ImageBrowsing
})
```

Shows `attachment`, nothing while it is null; `onContentChange` stores edits of a text attachment.

<a id="interface-ImageBrowsing"></a>

**`ImageBrowsing`** · `src/frontend/features/conversation/preview/AttachmentPreview.tsx:71-74` · interface · ×0 files · ×0 uses

```tsx
export interface ImageBrowsing
```

The images the preview of one of them browses, in the order the arrow keys walk them.
