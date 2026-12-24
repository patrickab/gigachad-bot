# `src/frontend/features/editor/canvas/CanvasContextMenu.tsx`

The canvas's long-press menu, offering to paste a clipboard image at the pressed point.

Consumes:
- The menu position in container pixels plus the canvas point it acts on, both fixed by the ink surface when the long press fired

Provides:
- Hands the pressed canvas point to the paste action, so the image lands where the user pressed and not in the view's center

Invariants:
- Mounted only while open: its outside-press listener is active for as long as it exists, its Escape listener only while its tab is the active one

Facts:
- The paste entry is disabled without a project, because pasted images are stored as project files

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
