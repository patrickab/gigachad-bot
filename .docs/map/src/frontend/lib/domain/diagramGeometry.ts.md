# `src/frontend/lib/domain/diagramGeometry.ts`

Geometry of a canvas diagram: where connections meet their shapes, the lines between them and which shape a point hits.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramShapes.tsx`](../../components/diagram/DiagramShapes.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`](../../features/editor/canvas/diagram/DiagramLayer.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](../../features/editor/canvas/diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../../features/editor/canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../../features/editor/canvas/ink/useInkSurface.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/lib/canvasExport.ts`](../canvasExport.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../canvasRender.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](../diagramDrawing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionLine`](#interface-ConnectionLine) | interface | ×7 | ×8 | A drawn connection: its SVG path, where its label sits and where its arrow head points. | `src/frontend/lib/domain/diagramGeometry.ts:16-24` |
| [`CANVAS_LOOK`](#interface-CANVAS_LOOK) | constant | ×5 | ×9 | Canvases are always hand-drawn, graphs let the user choose. | `src/frontend/lib/domain/diagramGeometry.ts:10` |
| [`DiagramLook`](#interface-DiagramLook) | type | ×5 | ×19 | How diagrams are drawn: with hand-traced outlines and handwriting, or exact. | `src/frontend/lib/domain/diagramGeometry.ts:7` |
| [`connectionEnds`](#interface-connectionEnds) | function | ×3 | ×3 | Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to. | `src/frontend/lib/domain/diagramGeometry.ts:66-96` |
| [`connectionLine`](#interface-connectionLine) | function | ×3 | ×3 | A line in right angles, straight between ends that lie on one axis. | `src/frontend/lib/domain/diagramGeometry.ts:99-116` |
| [`shapeAt`](#interface-shapeAt) | function | ×3 | ×4 | The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds. | `src/frontend/lib/domain/diagramGeometry.ts:122-131` |
| [`isSeeThrough`](#interface-isSeeThrough) | constant | ×2 | ×2 | Whether what lies under the shape shows through it and can be pressed there. | `src/frontend/lib/domain/diagramGeometry.ts:119` |
| [`sidePoint`](#interface-sidePoint) | function | ×1 | ×1 | The point on `side` of `box`, `share` of the way along it. | `src/frontend/lib/domain/diagramGeometry.ts:46-53` |
| [`facingSides`](#interface-facingSides) | function | ×0 | ×0 | The sides of `from` and `to` that face each other across the wider gap. | `src/frontend/lib/domain/diagramGeometry.ts:36-43` |

<a id="interface-ConnectionLine"></a>

**`ConnectionLine`** · `src/frontend/lib/domain/diagramGeometry.ts:16-24` · interface · ×7 files · ×8 uses

```ts
export interface ConnectionLine
```

A drawn connection: its SVG path, where its label sits and where its arrow head points.

<a id="interface-CANVAS_LOOK"></a>

**`CANVAS_LOOK`** · `src/frontend/lib/domain/diagramGeometry.ts:10` · constant · ×5 files · ×9 uses

```ts
export const CANVAS_LOOK: DiagramLook
```

Canvases are always hand-drawn, graphs let the user choose.

<a id="interface-DiagramLook"></a>

**`DiagramLook`** · `src/frontend/lib/domain/diagramGeometry.ts:7` · type · ×5 files · ×19 uses

```ts
export type DiagramLook
```

How diagrams are drawn: with hand-traced outlines and handwriting, or exact.

<a id="interface-connectionEnds"></a>

**`connectionEnds`** · `src/frontend/lib/domain/diagramGeometry.ts:66-96` · function · ×3 files · ×3 uses

```ts
export function connectionEnds(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionEnds>
```

Where every connection meets its shapes. Several on one side share it evenly, in the order of the shapes they lead to.

<a id="interface-connectionLine"></a>

**`connectionLine`** · `src/frontend/lib/domain/diagramGeometry.ts:99-116` · function · ×3 files · ×3 uses

```ts
export function connectionLine({ start, end }: ConnectionEnds): ConnectionLine
```

A line in right angles, straight between ends that lie on one axis.

<a id="interface-shapeAt"></a>

**`shapeAt`** · `src/frontend/lib/domain/diagramGeometry.ts:122-131` · function · ×3 files · ×4 uses

```ts
export function shapeAt(shapes: readonly CanvasShape[], { x, y }: Point, margin = 0): CanvasShape | undefined
```

The topmost shape under a point, `margin` around it included; a see-through one yields to a smaller shape it surrounds.

<a id="interface-isSeeThrough"></a>

**`isSeeThrough`** · `src/frontend/lib/domain/diagramGeometry.ts:119` · constant · ×2 files · ×2 uses

```ts
export const isSeeThrough
```

Whether what lies under the shape shows through it and can be pressed there.

<a id="interface-sidePoint"></a>

**`sidePoint`** · `src/frontend/lib/domain/diagramGeometry.ts:46-53` · function · ×1 files · ×1 uses

```ts
export function sidePoint(box: Rect, side: Side, share: number, gap: number): Point
```

The point on `side` of `box`, `share` of the way along it.

<a id="interface-facingSides"></a>

**`facingSides`** · `src/frontend/lib/domain/diagramGeometry.ts:36-43` · function · ×0 files · ×0 uses

```ts
export function facingSides(from: Rect, to: Rect): [Side, Side]
```

The sides of `from` and `to` that face each other across the wider gap.
