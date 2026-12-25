# `src/frontend/features/conversation/composer/DrawingCanvas.tsx`

The drawing pad opened from the message box: pen strokes and eraser, confirmed as an uploaded image.

Consumes:
- Pen and mouse input, and the theme's colors
- The chat and project the image is uploaded under

Provides:
- An uploaded JPEG attachment of the drawing

State:
- Strokes only in the dialog, lost when it closes

Facts:
- Touch is ignored so a resting palm does not draw; the pen's eraser tip removes whole strokes
- A click on the backdrop does nothing, because it must not discard the strokes
- A failed upload shows no error: the dialog stays open with the strokes for another try
- A stroke keeps the ink color of the theme it was drawn in

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/ModalBackdrop.tsx`](../../../components/ui/ModalBackdrop.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/canvasExport.ts`](../../../lib/canvasExport.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/palette.ts`](../../../lib/palette.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/LazyDrawingCanvas.ts`](LazyDrawingCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DrawingCanvas`](#interface-DrawingCanvas) | function | ×0 | ×0 |  | `src/frontend/features/conversation/composer/DrawingCanvas.tsx:47-263` |

<a id="interface-DrawingCanvas"></a>

**`DrawingCanvas`** · `src/frontend/features/conversation/composer/DrawingCanvas.tsx:47-263` · function · ×0 files · ×0 uses

```tsx
export function DrawingCanvas({ chatId, onConfirm, onClose, slug = null }: DrawingCanvasProps)
```
