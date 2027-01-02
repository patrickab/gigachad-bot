# `src/frontend/features/editor/snapViews.tsx`

Defines the editor's floating views: drawing canvases, C4 diagrams, documents and files on disk.

Each kind says how a view is titled and drawn, so it can float as a window or dock in the app.

Consumes:
- The snap-view system's definition of a view kind
- The canvas, architecture, document and file viewers, loaded on demand
- Saving of the open editors of a path

Provides:
- The four view kinds; canvas, diagram and document views open as tabs of their own surface, a file view as a generic `view` tab
- A document's title as the sidebar shows it
- Canvas, diagram and document views name a `save`, so closing one first saves what the editors of its path hold unsaved
- A file view only shows its file, never edits it

Invariants:
- View contents load on demand: the start page's bundle holds this module, which restores open views

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`](architecture/LazyArchitectureWindow.ts.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](canvas/LazyCanvas.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](openDocuments.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/CanvasLedge.tsx`](../../app/_components/CanvasLedge.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../workbench/snapWorkbenchView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`canvasView`](#interface-canvasView) | constant | ×2 | ×4 |  | `src/frontend/features/editor/snapViews.tsx:33-42` |
| [`fileView`](#interface-fileView) | constant | ×2 | ×2 | A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown. | `src/frontend/features/editor/snapViews.tsx:82-88` |
| [`diagramView`](#interface-diagramView) | constant | ×1 | ×1 |  | `src/frontend/features/editor/snapViews.tsx:54-62` |
| [`documentView`](#interface-documentView) | constant | ×1 | ×1 | A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. | `src/frontend/features/editor/snapViews.tsx:67-79` |
| [`useDocumentTitle`](#interface-useDocumentTitle) | function | ×1 | ×1 | Name of a document as the sidebar shows it. | `src/frontend/features/editor/snapViews.tsx:22-25` |

<a id="interface-canvasView"></a>

**`canvasView`** · `src/frontend/features/editor/snapViews.tsx:33-42` · constant · ×2 files · ×4 uses

```tsx
export const canvasView
```

<a id="interface-fileView"></a>

**`fileView`** · `src/frontend/features/editor/snapViews.tsx:82-88` · constant · ×2 files · ×2 uses

```tsx
export const fileView
```

A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown.

<a id="interface-diagramView"></a>

**`diagramView`** · `src/frontend/features/editor/snapViews.tsx:54-62` · constant · ×1 files · ×1 uses

```tsx
export const diagramView
```

<a id="interface-documentView"></a>

**`documentView`** · `src/frontend/features/editor/snapViews.tsx:67-79` · constant · ×1 files · ×1 uses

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
