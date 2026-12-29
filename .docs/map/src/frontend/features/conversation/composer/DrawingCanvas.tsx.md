# `src/frontend/features/conversation/composer/DrawingCanvas.tsx`

The composer's drawing pad: pen and eraser strokes, confirmed as an uploaded image. A failed confirm says why and keeps…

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
