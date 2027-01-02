# `src/frontend/features/conversation/preview/NeovimAttachment.tsx`

Lets a text attachment be edited in Neovim from its preview.

Consumes:
- The Neovim editor and its terminal session
- The preview's `onContentChange`, which stores the text
- An editor id from the preview, under which it registers its save

Provides:
- `:w` stores the buffer and `:q` closes
- The preview can save the unsaved buffer before it closes or switches view; a failure shows its reason above the editor and keeps the preview
- Without `onContentChange` nothing is stored

Facts:
- The buffer takes the text that was stored, which may hold merged changes of the source; otherwise the next `:w` would drop them

## Directory

- [`src/frontend/features/conversation/preview/`](../preview.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](AttachmentView.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../../editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../../editor/openDocuments.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](AttachmentPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimAttachment`](#interface-NeovimAttachment) | function | ×0 | ×0 | `:w` and `saveOpenDocument(editorId)` store the buffer, read-only without `onContentChange`; `:q` closes. | `src/frontend/features/conversation/preview/NeovimAttachment.tsx:13-44` |

<a id="interface-NeovimAttachment"></a>

**`NeovimAttachment`** · `src/frontend/features/conversation/preview/NeovimAttachment.tsx:13-44` · function · ×0 files · ×0 uses

```tsx
export function NeovimAttachment({ editorId, attachment, content, onContentChange, onClose }: {
  editorId: string
  attachment: Attachment
  content: string
  onContentChange?: ContentChange
  onClose: () => void
})
```

`:w` and `saveOpenDocument(editorId)` store the buffer, read-only without `onContentChange`; `:q` closes.
