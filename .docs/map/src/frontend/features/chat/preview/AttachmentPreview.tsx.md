# `src/frontend/features/chat/preview/AttachmentPreview.tsx`

Opens a chat attachment in full: an image in a floating window, anything else in the tab's side panel.

Text can be read rendered or edited in Neovim; a PDF can be switched to its extracted text when there is one.

Consumes:
- An attachment, and the user's Neovim setting

Provides:
- The full preview, with edits handed to the caller to store

Invariants:
- Neovim is loaded on first use only: a static import puts the terminal in the start page's bundle

Facts:
- For a text attachment Neovim is offered whenever it is available; the user's preference only makes it the default view
- In the rendered view only markdown files can change, through their task checkboxes

## Directory

- [`src/frontend/features/chat/preview/`](../preview.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/features/chat/preview/NeovimAttachment.tsx`](NeovimAttachment.tsx.md)
- [`src/frontend/features/chat/useAttachmentLabel.ts`](../useAttachmentLabel.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../editor/FilePanel.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../ChatContainer.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../composer/ChatInput.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachmentPreview`](#interface-AttachmentPreview) | function | ×3 | ×3 | Show `attachment`, nothing while it is null: an image in a floating window, anything else in the tab's file panel. | `src/frontend/features/chat/preview/AttachmentPreview.tsx:90-98` |

<a id="interface-AttachmentPreview"></a>

**`AttachmentPreview`** · `src/frontend/features/chat/preview/AttachmentPreview.tsx:90-98` · function · ×3 files · ×3 uses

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
