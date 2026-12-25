# `src/frontend/features/conversation/preview/NeovimAttachment.tsx`

Opens a text attachment of a chat in Neovim, saving through the chat and closing on `:q`.

Consumes:
- The attachment's text and the caller's function to store an edit

Provides:
- An editor whose `:w` stores the text in the attachment, handing on the base the session names, since a send can re-read the attachment while the buffer holds older text

Facts:
- A save answers the stored text, which may hold merged changes: the buffer has to take it, or the next `:w` drops them
- Without a store function a write is answered with the original text, so nothing is saved

## Directory

- [`src/frontend/features/conversation/preview/`](../preview.md)

## Imports

- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../../editor/NeovimEditor.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](AttachmentPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimAttachment`](#interface-NeovimAttachment) | function | ×0 | ×0 | Text attachment in Neovim: `:w` stores the buffer through `onContentChange` (read-only without it), `:q` closes. | `src/frontend/features/conversation/preview/NeovimAttachment.tsx:11-23` |

<a id="interface-NeovimAttachment"></a>

**`NeovimAttachment`** · `src/frontend/features/conversation/preview/NeovimAttachment.tsx:11-23` · function · ×0 files · ×0 uses

```tsx
export function NeovimAttachment({ attachment, content, onContentChange, onClose }: {
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
})
```

Text attachment in Neovim: `:w` stores the buffer through `onContentChange` (read-only without it), `:q` closes.
