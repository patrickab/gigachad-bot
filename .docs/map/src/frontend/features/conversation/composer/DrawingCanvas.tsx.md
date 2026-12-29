# `src/frontend/features/conversation/composer/DrawingCanvas.tsx`

Drawing pad of the message box, whose pen strokes are uploaded as an image on confirm.

Consumes:
- Stroke outlines and their rendering to JPEG
- The file upload of the chat and project
- Theme colours for ink and paper
- The key scope and whether the tab is active, for the undo shortcut

Provides:
- `onConfirm` gets the uploaded attachment; a failed upload or confirm says why and keeps the strokes
- A click outside does not close it, so strokes are not lost

State:
- The strokes live in the component and are gone when it closes

Facts:
- Touch pointers are ignored, so a hand resting on the screen draws nothing
- Erasing works with a pen's eraser button and removes whole strokes near the pointer
- Pressure is simulated, because live pen input carries no real pressure
- Each stroke keeps the colour it was drawn with
- The error line lies over the drawing: beside it, it would shrink the area the export takes

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/usePaletteKey.ts`](../../../hooks/usePaletteKey.ts.md)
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
| [`DrawingCanvas`](#interface-DrawingCanvas) | function | ×0 | ×0 |  | `src/frontend/features/conversation/composer/DrawingCanvas.tsx:47-215` |

<a id="interface-DrawingCanvas"></a>

**`DrawingCanvas`** · `src/frontend/features/conversation/composer/DrawingCanvas.tsx:47-215` · function · ×0 files · ×0 uses

```tsx
export function DrawingCanvas({ chatId, onConfirm, onClose, slug = null }: DrawingCanvasProps)
```
