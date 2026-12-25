# `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`

Draws a page or an image lying on the canvas, with its move, resize and delete controls.

Frames are the parts of a canvas you draw over: blank A4 pages and project images. They sit in the canvas SVG below the ink.

Consumes:
- Raw image files through the file viewer

Provides:
- Reports an image's measured aspect ratio, from which the canvas derives the frame's height

Invariants:
- Frame content must stay transparent to the pointer, so ink can be drawn over it; only the drag band, corner and delete button react
- Controls are sized in screen pixels divided by the zoom, so they look the same at every zoom

Facts:
- When the loaded SVG image exposes no natural size, a separate image element is loaded to measure it
- An image that fails to load shows the shared missing-file state and can still be moved or deleted

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../../components/content/MissingFile.tsx.md)
- [`src/frontend/components/ui/snap-view/frame.ts`](../../../../components/ui/snap-view/frame.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../selection/useCanvasDrag.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasFrameView`](#interface-CanvasFrameView) | function | ×1 | ×1 | A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button. | `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:25-112` |

<a id="interface-CanvasFrameView"></a>

**`CanvasFrameView`** · `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:25-112` · function · ×1 files · ×1 uses

```tsx
export function CanvasFrameView({ frame: f, aspect, scale, onDragStart, onRemove, onAspect }: CanvasFrameViewProps)
```

A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button.
