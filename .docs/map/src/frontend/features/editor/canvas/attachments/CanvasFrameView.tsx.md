# `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/lib/backend/urls.ts`](../../../../lib/backend/urls.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasFrameView`](#interface-CanvasFrameView) | function | ×1 | ×1 | A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button. | `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:19-100` |

<a id="interface-CanvasFrameView"></a>

**`CanvasFrameView`** · `src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx:19-100` · function · ×1 files · ×1 uses

```tsx
export function CanvasFrameView({ frame: f, aspect, scale, onDragStart, onRemove, onAspect }: CanvasFrameViewProps)
```

A page or image frame: pointer-transparent content with a top drag band, resize corner and delete button.
