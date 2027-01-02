# `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`

Loads the annotatable PDF viewer on demand, in the browser only

Keeps the PDF rendering libraries out of the bundles of the workspace's document tab, the editor's floating document views and the canvas's PDF windows.

Provides:
- The annotatable PDF viewer as a separately loaded component that renders nothing on the server and until its code arrives

Invariants:
- It must stay a module of its own: a static import of the viewer pulls react-pdf and pdf.js into every importer's bundle

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](AnnotatedPdfViewer.tsx.md)
- [`src/frontend/hooks/lazyView.tsx`](../../../hooks/lazyView.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../DocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../canvas/attachments/CanvasAttachmentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAnnotatedPdfViewer`](#interface-LazyAnnotatedPdfViewer) | constant | ×3 | ×3 |  | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6` |

<a id="interface-LazyAnnotatedPdfViewer"></a>

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6` · constant · ×3 files · ×3 uses

```ts
export const LazyAnnotatedPdfViewer
```
