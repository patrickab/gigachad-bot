# `src/frontend/features/editor/canvas/LazyCanvas.ts`

Loads the canvas editors on demand, so pages that only might show a canvas stay small.

Other parts of the app open canvases through these browser-only, lazily loaded wrappers. A static import of an editor would pull ink, camera, attachments and sync code into the importer's bundle.

Provides:
- Lazy versions of the canvas workspace, the database canvas editor, the file canvas editor and the shared canvas
- A context that receives a finished canvas screenshot as PNG unless a newer capture has started, for example to attach it to the canvas's chat

Invariants:
- This file must not import canvas code statically, only through dynamic imports

Facts:
- The screenshot context lives here and not beside the screenshot code, so its provider stays out of the canvas bundle

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CompanionCanvas.tsx`](CompanionCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/SharedCanvas.tsx`](SharedCanvas.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/share/page.tsx`](../../../app/share/page.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../DocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](../snapViews.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasCaptureContext`](#interface-CanvasCaptureContext) | constant | ×2 | ×3 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`LazyCanvasDocumentEditor`](#interface-LazyCanvasDocumentEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:15-18` |
| [`LazyCompanionCanvas`](#interface-LazyCompanionCanvas) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments,… | `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` |
| [`LazyFileCanvasEditor`](#interface-LazyFileCanvasEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:20-23` |
| [`LazySharedCanvas`](#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |

<a id="interface-CanvasCaptureContext"></a>

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:7` · constant · ×2 files · ×3 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not beside the screenshot code, so its provider stays out of the canvas bundle.

<a id="interface-LazyCanvasDocumentEditor"></a>

**`LazyCanvasDocumentEditor`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:15-18` · constant · ×1 files · ×1 uses

```ts
export const LazyCanvasDocumentEditor
```

<a id="interface-LazyCompanionCanvas"></a>

**`LazyCompanionCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` · constant · ×1 files · ×1 uses

```ts
export const LazyCompanionCanvas
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments, mutation sync) into every importer's bundle.

<a id="interface-LazyFileCanvasEditor"></a>

**`LazyFileCanvasEditor`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:20-23` · constant · ×1 files · ×1 uses

```ts
export const LazyFileCanvasEditor
```

<a id="interface-LazySharedCanvas"></a>

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```
