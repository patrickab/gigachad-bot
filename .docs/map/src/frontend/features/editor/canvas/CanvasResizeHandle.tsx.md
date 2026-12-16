# `src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](attachments/CanvasAttachmentWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasResizeHandle`](#interface-CanvasResizeHandle) | function | ×2 | ×2 | Bottom-right corner grip of an HTML canvas element; dragging it resizes. | `src/frontend/features/editor/canvas/CanvasResizeHandle.tsx:6-20` |

<a id="interface-CanvasResizeHandle"></a>

**`CanvasResizeHandle`** · `src/frontend/features/editor/canvas/CanvasResizeHandle.tsx:6-20` · function · ×2 files · ×2 uses

```tsx
export function CanvasResizeHandle({ onDragStart, className }: {
  onDragStart: (mode: "resize", clientX: number, clientY: number) => void
  className?: string
})
```

Bottom-right corner grip of an HTML canvas element; dragging it resizes.
