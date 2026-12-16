# `src/frontend/features/editor/canvas/CanvasContextMenu.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](ink/useInkSurface.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasContextMenu`](#interface-CanvasContextMenu) | function | ×1 | ×1 | The long-press menu, mounted only while open: any press elsewhere or Escape closes it. | `src/frontend/features/editor/canvas/CanvasContextMenu.tsx:9-36` |

<a id="interface-CanvasContextMenu"></a>

**`CanvasContextMenu`** · `src/frontend/features/editor/canvas/CanvasContextMenu.tsx:9-36` · function · ×1 files · ×1 uses

```tsx
export function CanvasContextMenu({ at, canPaste, onClose, onPasteImage }: {
  at: CanvasContextMenuAt
  canPaste: boolean
  onClose: () => void
  onPasteImage: (canvasX: number, canvasY: number) => void
})
```

The long-press menu, mounted only while open: any press elsewhere or Escape closes it.
