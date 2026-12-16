# `src/frontend/features/chat/preview/NeovimAttachment.tsx`

?

## Directory

- [`src/frontend/features/chat/preview/`](../preview.md)

## Imports

- [`src/frontend/features/chat/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../../editor/NeovimEditor.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](AttachmentPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimAttachment`](#interface-NeovimAttachment) | function | ×0 | ×0 | Text attachment in Neovim: `:w` stores the buffer through `onContentChange` (read-only without it), `:q` closes. | `src/frontend/features/chat/preview/NeovimAttachment.tsx:9-22` |

<a id="interface-NeovimAttachment"></a>

**`NeovimAttachment`** · `src/frontend/features/chat/preview/NeovimAttachment.tsx:9-22` · function · ×0 files · ×0 uses

```tsx
export function NeovimAttachment({ attachment, content, onContentChange, onClose }: {
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
})
```

Text attachment in Neovim: `:w` stores the buffer through `onContentChange` (read-only without it), `:q` closes.
