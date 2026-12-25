# `src/frontend/features/conversation/preview/AttachmentView.tsx`

The ways an attachment can be drawn: its icon, its text as formatted markdown, or the image, video or PDF itself.

The building blocks behind the hover card, the full preview and the attachment chips.

Consumes:
- Attachment records with their type, content and extracted text

Provides:
- The markdown to show for any text attachment: code becomes a highlighted block
- Rendered and raw views
- The contract for storing an edit, which may name the text it was made from and may answer the stored text, and whose rejection means the edit did not happen

Invariants:
- Text shown with rewritten image paths is read-only, or those paths would be saved into the file

Facts:
- A failed save of an edit in the rendered view shows its error above the text
- Media whose file is gone shows the shared missing state

## Directory

- [`src/frontend/features/conversation/preview/`](../preview.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/LazyPdfViewer.tsx`](../../../components/content/LazyPdfViewer.tsx.md)
- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/conversation/MessageAttachments.tsx`](../MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](../composer/AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/preview/NeovimAttachment.tsx`](NeovimAttachment.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachmentIcon`](#interface-AttachmentIcon) | function | ×2 | ×2 | Icon by mime: image, PDF, else `generic`. `size` is the Tailwind height/width pair; text files are muted unless… | `src/frontend/features/conversation/preview/AttachmentView.tsx:35-41` |
| [`ContentChange`](#interface-ContentChange) | type | ×2 | ×3 | Store an edited attachment text, answering the stored one when known. A rejection means the source could not be saved… | `src/frontend/features/conversation/preview/AttachmentView.tsx:20` |
| [`PDF_MIME`](#interface-PDF_MIME) | constant | ×2 | ×4 |  | `src/frontend/features/conversation/preview/AttachmentView.tsx:16` |
| [`renderableMarkdown`](#interface-renderableMarkdown) | function | ×2 | ×2 | Markdown to render: a PDF's extraction, a markdown file as itself, other text as a code block highlighted by extension. | `src/frontend/features/conversation/preview/AttachmentView.tsx:28-32` |
| [`RawAttachment`](#interface-RawAttachment) | function | ×1 | ×1 | Image, video or PDF as itself, nothing for other kinds. | `src/frontend/features/conversation/preview/AttachmentView.tsx:63-79` |
| [`RenderedAttachment`](#interface-RenderedAttachment) | function | ×1 | ×1 | Rendered markdown typeset with LaTeX, from `renderableMarkdown`. Edits call `onContentChange`; a text shown with… | `src/frontend/features/conversation/preview/AttachmentView.tsx:44-60` |
| [`isMarkdownAttachment`](#interface-isMarkdownAttachment) | function | ×1 | ×1 | Whether the attachment's own text is markdown, so rendering it may edit it (task-list checkboxes). | `src/frontend/features/conversation/preview/AttachmentView.tsx:23-25` |

<a id="interface-AttachmentIcon"></a>

**`AttachmentIcon`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:35-41` · function · ×2 files · ×2 uses

```tsx
export function AttachmentIcon({ mime, generic, size, genericMuted = true }: { mime: string; generic: LucideIcon; size: string; genericMuted?: boolean })
```

Icon by mime: image, PDF, else `generic`. `size` is the Tailwind height/width pair; text files are muted unless `genericMuted` is false.

<a id="interface-ContentChange"></a>

**`ContentChange`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:20` · type · ×2 files · ×3 uses

```tsx
export type ContentChange
```

Store an edited attachment text, answering the stored one when known. A rejection means the source could not be saved and the edit did not happen.
 `base` is the text the edit was made from, left out when that is the attachment's present text.

<a id="interface-PDF_MIME"></a>

**`PDF_MIME`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:16` · constant · ×2 files · ×4 uses

```tsx
export const PDF_MIME
```

<a id="interface-renderableMarkdown"></a>

**`renderableMarkdown`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:28-32` · function · ×2 files · ×2 uses

```tsx
export function renderableMarkdown(attachment: Attachment): string | null
```

Markdown to render: a PDF's extraction, a markdown file as itself, other text as a code block highlighted by extension.

<a id="interface-RawAttachment"></a>

**`RawAttachment`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:63-79` · function · ×1 files · ×1 uses

```tsx
export function RawAttachment({ attachment }: { attachment: Attachment })
```

Image, video or PDF as itself, nothing for other kinds.

<a id="interface-RenderedAttachment"></a>

**`RenderedAttachment`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:44-60` · function · ×1 files · ×1 uses

```tsx
export function RenderedAttachment({ attachment, markdown, onContentChange }: {
  attachment: Attachment
  markdown: string
  onContentChange?: ContentChange
})
```

Rendered markdown typeset with LaTeX, from `renderableMarkdown`. Edits call `onContentChange`; a text shown with rewritten image paths is read-only, or they would be saved into it.

<a id="interface-isMarkdownAttachment"></a>

**`isMarkdownAttachment`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:23-25` · function · ×1 files · ×1 uses

```tsx
export function isMarkdownAttachment(attachment: Attachment): boolean
```

Whether the attachment's own text is markdown, so rendering it may edit it (task-list checkboxes).
