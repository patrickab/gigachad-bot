# `src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`

The corner grip that resizes text notes and attachment windows on the canvas.

Provides:
- Starts a resize drag by handing over the press (pointer id and position); the canvas's window-level drag does the resizing

Facts:
- It stops the press from bubbling, otherwise the canvas underneath would start panning
- Frames do not use it: they live in the SVG and draw their own grip

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](selection/useCanvasDrag.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](attachments/CanvasAttachmentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasResizeHandle`](#interface-CanvasResizeHandle) | function | ×2 | ×2 | Bottom-right corner grip of an HTML canvas element; dragging it resizes. | `src/frontend/features/editor/canvas/CanvasResizeHandle.tsx:8-22` |

<a id="interface-CanvasResizeHandle"></a>

**`CanvasResizeHandle`** · `src/frontend/features/editor/canvas/CanvasResizeHandle.tsx:8-22` · function · ×2 files · ×2 uses

```tsx
export function CanvasResizeHandle({ onDragStart, className }: {
  onDragStart: (mode: "resize", press: DragPress) => void
  className?: string
})
```

Bottom-right corner grip of an HTML canvas element; dragging it resizes.
