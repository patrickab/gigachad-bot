# `src/frontend/components/diagram/DiagramShapes.tsx`

The SVG drawing of diagram shapes and connections, in canvas units, for the canvas and the phone's viewer.

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/lib/diagramDrawing.ts`](../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../lib/domain/diagramGeometry.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../../features/editor/canvas/camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`](../../features/editor/canvas/diagram/DiagramLayer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionDrawing`](#interface-ConnectionDrawing) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:74-106` |
| [`ShapeDrawing`](#interface-ShapeDrawing) | constant | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramShapes.tsx:48-72` |
| [`diagramColor`](#interface-diagramColor) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:11` |
| [`useConnectionLines`](#interface-useConnectionLines) | function | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:25-30` |
| [`useDiagramTextMeasure`](#interface-useDiagramTextMeasure) | function | ×2 | ×2 | Measures text in the look's font, anew once the fonts have loaded. | `src/frontend/components/diagram/DiagramShapes.tsx:14-23` |
| [`DrawnPaths`](#interface-DrawnPaths) | function | ×1 | ×1 |  | `src/frontend/components/diagram/DiagramShapes.tsx:32-46` |

<a id="interface-ConnectionDrawing"></a>

**`ConnectionDrawing`** · `src/frontend/components/diagram/DiagramShapes.tsx:74-106` · constant · ×2 files · ×2 uses

```tsx
export const ConnectionDrawing
```

<a id="interface-ShapeDrawing"></a>

**`ShapeDrawing`** · `src/frontend/components/diagram/DiagramShapes.tsx:48-72` · constant · ×2 files · ×3 uses

```tsx
export const ShapeDrawing
```

<a id="interface-diagramColor"></a>

**`diagramColor`** · `src/frontend/components/diagram/DiagramShapes.tsx:11` · constant · ×2 files · ×2 uses

```tsx
export const diagramColor
```

<a id="interface-useConnectionLines"></a>

**`useConnectionLines`** · `src/frontend/components/diagram/DiagramShapes.tsx:25-30` · function · ×2 files · ×2 uses

```tsx
export function useConnectionLines(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionLine>
```

<a id="interface-useDiagramTextMeasure"></a>

**`useDiagramTextMeasure`** · `src/frontend/components/diagram/DiagramShapes.tsx:14-23` · function · ×2 files · ×2 uses

```tsx
export function useDiagramTextMeasure(look: DiagramLook): (text: string) => number
```

Measures text in the look's font, anew once the fonts have loaded.

<a id="interface-DrawnPaths"></a>

**`DrawnPaths`** · `src/frontend/components/diagram/DiagramShapes.tsx:32-46` · function · ×1 files · ×1 uses

```tsx
export function DrawnPaths({ paths, color }: { paths: readonly DrawnPath[]; color: DiagramColor })
```
