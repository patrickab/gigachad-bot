# `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`

A page or image frame on the canvas: pointer-transparent content with drag band, resize corner and delete button.

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../../components/content/MissingFile.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasFrameView`](#interface-CanvasFrameView) | function | ×1 | ×1 | A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button. | `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:23-110` |

<a id="interface-CanvasFrameView"></a>

**`CanvasFrameView`** · `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:23-110` · function · ×1 files · ×1 uses

```tsx
export function CanvasFrameView({ frame: f, aspect, scale, onDragStart, onRemove, onAspect }: CanvasFrameViewProps)
```

A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button.
