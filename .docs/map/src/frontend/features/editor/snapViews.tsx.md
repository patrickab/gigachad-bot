# `src/frontend/features/editor/snapViews.tsx`

The editor's views that float and snap (`components/ui/snap-view`): drawings, C4 diagrams, documents and files on disk.

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](architecture/LazyArchitectureWindow.ts.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](canvas/LazyCanvas.ts.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](pdf/LazyAnnotatedPdfViewer.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../workbench/snapWorkbenchView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`canvasView`](#interface-canvasView) | constant | ×2 | ×3 |  | `src/frontend/features/editor/snapViews.tsx:31-38` |
| [`fileView`](#interface-fileView) | constant | ×2 | ×2 | A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown. | `src/frontend/features/editor/snapViews.tsx:76-82` |
| [`diagramView`](#interface-diagramView) | constant | ×1 | ×1 |  | `src/frontend/features/editor/snapViews.tsx:50-57` |
| [`documentView`](#interface-documentView) | constant | ×1 | ×1 | A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. | `src/frontend/features/editor/snapViews.tsx:62-73` |
| [`useDocumentTitle`](#interface-useDocumentTitle) | function | ×1 | ×1 | Name of a document as the sidebar shows it. | `src/frontend/features/editor/snapViews.tsx:22-25` |

<a id="interface-canvasView"></a>

**`canvasView`** · `src/frontend/features/editor/snapViews.tsx:31-38` · constant · ×2 files · ×3 uses

```tsx
export const canvasView
```

<a id="interface-fileView"></a>

**`fileView`** · `src/frontend/features/editor/snapViews.tsx:76-82` · constant · ×2 files · ×2 uses

```tsx
export const fileView
```

A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown.

<a id="interface-diagramView"></a>

**`diagramView`** · `src/frontend/features/editor/snapViews.tsx:50-57` · constant · ×1 files · ×1 uses

```tsx
export const diagramView
```

<a id="interface-documentView"></a>

**`documentView`** · `src/frontend/features/editor/snapViews.tsx:62-73` · constant · ×1 files · ×1 uses

```tsx
export const documentView
```

A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images.

<a id="interface-useDocumentTitle"></a>

**`useDocumentTitle`** · `src/frontend/features/editor/snapViews.tsx:22-25` · function · ×1 files · ×1 uses

```tsx
export function useDocumentTitle({ path, projectSlug, title }: SnapParams): string
```

Name of a document as the sidebar shows it.
