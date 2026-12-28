# `src/frontend/features/conversation/preview/NeovimAttachment.tsx`

A text attachment edited in Neovim, stored through the preview's `onContentChange`.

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
| [`NeovimAttachment`](#interface-NeovimAttachment) | function | ×0 | ×0 | `:w` stores the buffer, read-only without `onContentChange`; `:q` closes. | `src/frontend/features/conversation/preview/NeovimAttachment.tsx:10-23` |

<a id="interface-NeovimAttachment"></a>

**`NeovimAttachment`** · `src/frontend/features/conversation/preview/NeovimAttachment.tsx:10-23` · function · ×0 files · ×0 uses

```tsx
export function NeovimAttachment({ attachment, content, onContentChange, onClose }: {
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
})
```

`:w` stores the buffer, read-only without `onContentChange`; `:q` closes.
