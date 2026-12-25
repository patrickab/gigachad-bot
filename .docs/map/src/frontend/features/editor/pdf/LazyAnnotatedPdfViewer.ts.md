# `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`

Loads the annotatable PDF viewer on demand, in the browser only

Keeps the PDF rendering libraries out of the bundles of the workspace's document tab and the canvas's PDF windows.

Provides:
- The annotatable PDF viewer as a separately loaded component without server rendering

Invariants:
- It must stay a module of its own: a static import of the viewer pulls react-pdf and pdf.js into every importer's bundle

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](AnnotatedPdfViewer.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../snapViews.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyAnnotatedPdfViewer`](#interface-LazyAnnotatedPdfViewer) | constant | ×3 | ×3 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |

<a id="interface-LazyAnnotatedPdfViewer"></a>

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` · constant · ×3 files · ×3 uses

```ts
export const LazyAnnotatedPdfViewer
```

Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle.
