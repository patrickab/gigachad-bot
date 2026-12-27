# `src/frontend/features/conversation/composer/DrawingCanvas.tsx`

Full-screen drawing pad of the composer: pen and eraser strokes, confirmed as an uploaded image attachment.

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/ModalBackdrop.tsx`](../../../components/ui/ModalBackdrop.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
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
| [`DrawingCanvas`](#interface-DrawingCanvas) | function | ×0 | ×0 |  | `src/frontend/features/conversation/composer/DrawingCanvas.tsx:49-268` |

<a id="interface-DrawingCanvas"></a>

**`DrawingCanvas`** · `src/frontend/features/conversation/composer/DrawingCanvas.tsx:49-268` · function · ×0 files · ×0 uses

```tsx
export function DrawingCanvas({ chatId, onConfirm, onClose, slug = null }: DrawingCanvasProps)
```
