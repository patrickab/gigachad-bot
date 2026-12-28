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
| [`AttachmentIcon`](#interface-AttachmentIcon) | function | ×2 | ×2 | `size` is the Tailwind height and width pair; `genericMuted` mutes the `generic` icon. | `src/frontend/features/conversation/preview/AttachmentView.tsx:33-39` |
| [`ContentChange`](#interface-ContentChange) | type | ×2 | ×3 | Stores an edited text and answers the stored one when known; a rejection means nothing was saved. `base` is the text… | `src/frontend/features/conversation/preview/AttachmentView.tsx:19` |
| [`PDF_MIME`](#interface-PDF_MIME) | constant | ×2 | ×4 |  | `src/frontend/features/conversation/preview/AttachmentView.tsx:15` |
| [`renderableMarkdown`](#interface-renderableMarkdown) | function | ×2 | ×2 | A PDF's extraction, a markdown file as itself, other text as a code block. | `src/frontend/features/conversation/preview/AttachmentView.tsx:26-30` |
| [`RawAttachment`](#interface-RawAttachment) | function | ×1 | ×1 |  | `src/frontend/features/conversation/preview/AttachmentView.tsx:60-76` |
| [`RenderedAttachment`](#interface-RenderedAttachment) | function | ×1 | ×1 |  | `src/frontend/features/conversation/preview/AttachmentView.tsx:41-58` |
| [`isMarkdownAttachment`](#interface-isMarkdownAttachment) | function | ×1 | ×1 |  | `src/frontend/features/conversation/preview/AttachmentView.tsx:21-23` |

<a id="interface-AttachmentIcon"></a>

**`AttachmentIcon`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:33-39` · function · ×2 files · ×2 uses

```tsx
export function AttachmentIcon({ mime, generic, size, genericMuted = true }: { mime: string; generic: LucideIcon; size: string; genericMuted?: boolean })
```

`size` is the Tailwind height and width pair; `genericMuted` mutes the `generic` icon.

<a id="interface-ContentChange"></a>

**`ContentChange`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:19` · type · ×2 files · ×3 uses

```tsx
export type ContentChange
```

Stores an edited text and answers the stored one when known; a rejection means nothing was saved.
 `base` is the text the edit was made from, left out when that is the attachment's present one.

<a id="interface-PDF_MIME"></a>

**`PDF_MIME`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:15` · constant · ×2 files · ×4 uses

```tsx
export const PDF_MIME
```

<a id="interface-renderableMarkdown"></a>

**`renderableMarkdown`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:26-30` · function · ×2 files · ×2 uses

```tsx
export function renderableMarkdown(attachment: Attachment): string | null
```

A PDF's extraction, a markdown file as itself, other text as a code block.

<a id="interface-RawAttachment"></a>

**`RawAttachment`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:60-76` · function · ×1 files · ×1 uses

```tsx
export function RawAttachment({ attachment }: { attachment: Attachment })
```

<a id="interface-RenderedAttachment"></a>

**`RenderedAttachment`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:41-58` · function · ×1 files · ×1 uses

```tsx
export function RenderedAttachment({ attachment, markdown, onContentChange }: {
  attachment: Attachment
  markdown: string
  onContentChange?: ContentChange
})
```

<a id="interface-isMarkdownAttachment"></a>

**`isMarkdownAttachment`** · `src/frontend/features/conversation/preview/AttachmentView.tsx:21-23` · function · ×1 files · ×1 uses

```tsx
export function isMarkdownAttachment(attachment: Attachment): boolean
```
