# `src/frontend/features/mobile/canvas/CanvasViewer.tsx`

Shows a whole canvas read-only on the phone, moved with one finger and zoomed with two.

A canvas is a free drawing surface with ink, images, notes and embedded file windows; editing stays on the desktop. Embedded files show as tiles that open the phone's own view of that file.

Consumes:
- A parsed canvas document, which can change while it is shown, and the key it is stored under
- The shared drawing code for ink, so strokes look as on the desktop
- The touch camera hook of the phone's read-only surfaces for pan and pinch

Provides:
- Tiles that lead to the phone's document, PDF, architecture or canvas page; a file view learns the canvas it was opened from, so Back returns there

Invariants:
- Pan and zoom change only a CSS transform around memoised content, so moving re-renders nothing on the canvas

State:
- The camera, in component state; fitted once on first show and kept through later document updates

Facts:
- An inline nested canvas has no file, so its tile is not tappable

## Directory

- [`src/frontend/features/mobile/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/diagram/DiagramShapes.tsx`](../../../components/diagram/DiagramShapes.tsx.md)
- [`src/frontend/features/mobile/canvas/canvasGeometry.ts`](canvasGeometry.ts.md)
- [`src/frontend/features/mobile/canvas/useTouchCamera.ts`](useTouchCamera.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasBounds.ts`](../../../lib/domain/canvasBounds.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../../app/m/canvas/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasViewer`](#interface-CanvasViewer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:43-66` |

<a id="interface-CanvasViewer"></a>

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:43-66` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument })
```
