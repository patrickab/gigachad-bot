# `src/frontend/components/content/MissingFile.tsx`

The shared "File missing" placeholder, with image and video elements that fall back to it.

A stored file can be gone while messages, documents or canvases still refer to it. This gives all of them one look for that case instead of a broken image.

Consumes:
- The browser's load error of an image or video, which carries no status

Provides:
- A placeholder naming the missing file, scalable as a whole through one font size
- Image and video elements that switch to the placeholder when their source fails
- A font size for frames measured in canvas units, so the placeholder reads at the zoom that shows the frame

Invariants:
- The placeholder uses phrasing content only, because markdown shows it inside a paragraph

State:
- The source that failed is remembered per element, so a new source is tried again

Facts:
- Any load failure reads as missing, a network or decoding error included

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/PlotDraft.tsx`](PlotDraft.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/pdf/PdfLoadFailure.tsx`](pdf/PdfLoadFailure.tsx.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../../features/conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../../features/conversation/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileImage`](#interface-FileImage) | function | ×7 | ×7 |  | `src/frontend/components/content/MissingFile.tsx:44-49` |
| [`MissingFile`](#interface-MissingFile) | function | ×4 | ×4 | Says that the file `name` is missing; `fontSize` (px) scales the whole notice. | `src/frontend/components/content/MissingFile.tsx:10-22` |
| [`useLoadFailure`](#interface-useLoadFailure) | function | ×3 | ×3 |  | `src/frontend/components/content/MissingFile.tsx:29-35` |
| [`FileVideo`](#interface-FileVideo) | function | ×2 | ×2 |  | `src/frontend/components/content/MissingFile.tsx:51-55` |
| [`frameFontSize`](#interface-frameFontSize) | function | ×2 | ×2 | The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole. | `src/frontend/components/content/MissingFile.tsx:25-27` |

<a id="interface-FileImage"></a>

**`FileImage`** · `src/frontend/components/content/MissingFile.tsx:44-49` · function · ×7 files · ×7 uses

```tsx
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">)
```

<a id="interface-MissingFile"></a>

**`MissingFile`** · `src/frontend/components/content/MissingFile.tsx:10-22` · function · ×4 files · ×4 uses

```tsx
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string })
```

Says that the file `name` is missing; `fontSize` (px) scales the whole notice.

<a id="interface-useLoadFailure"></a>

**`useLoadFailure`** · `src/frontend/components/content/MissingFile.tsx:29-35` · function · ×3 files · ×3 uses

```tsx
export function useLoadFailure(source: string | undefined)
```

<a id="interface-FileVideo"></a>

**`FileVideo`** · `src/frontend/components/content/MissingFile.tsx:51-55` · function · ×2 files · ×2 uses

```tsx
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">)
```

<a id="interface-frameFontSize"></a>

**`frameFontSize`** · `src/frontend/components/content/MissingFile.tsx:25-27` · function · ×2 files · ×2 uses

```tsx
export function frameFontSize(width: number): number
```

The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole.
