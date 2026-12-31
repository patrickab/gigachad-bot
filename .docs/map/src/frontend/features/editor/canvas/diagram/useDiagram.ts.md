# `src/frontend/features/editor/canvas/diagram/useDiagram.ts`

Editing of a canvas's diagram: placing, selecting, moving, resizing, connecting and labelling its shapes.

## Directory

- [`src/frontend/features/editor/canvas/diagram/`](../diagram.md)

## Imports

- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../selection/useCanvasDrag.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`](DiagramLayer.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramTools.tsx`](DiagramTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../ink/useInkSurface.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramTool`](#interface-DiagramTool) | type | ×3 | ×6 | What the next press on the canvas places. | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:12` |
| [`Diagram`](#interface-Diagram) | type | ×2 | ×3 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:272` |
| [`ConnectionDraft`](#interface-ConnectionDraft) | interface | ×1 | ×1 | A connection being dragged from a shape to the pointer. | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:17` |
| [`ResizeCorner`](#interface-ResizeCorner) | interface | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:14` |
| [`newConnection`](#interface-newConnection) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:38-40` |
| [`newShape`](#interface-newShape) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:29-31` |
| [`useDiagram`](#interface-useDiagram) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:69-270` |

<a id="interface-DiagramTool"></a>

**`DiagramTool`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:12` · type · ×3 files · ×6 uses

```ts
export type DiagramTool
```

What the next press on the canvas places.

<a id="interface-Diagram"></a>

**`Diagram`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:272` · type · ×2 files · ×3 uses

```ts
export type Diagram
```

<a id="interface-ConnectionDraft"></a>

**`ConnectionDraft`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:17` · interface · ×1 files · ×1 uses

```ts
export interface ConnectionDraft
```

A connection being dragged from a shape to the pointer.

<a id="interface-ResizeCorner"></a>

**`ResizeCorner`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:14` · interface · ×1 files · ×1 uses

```ts
export interface ResizeCorner
```

<a id="interface-newConnection"></a>

**`newConnection`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function newConnection(from: string, to: string, color: DiagramColor): CanvasConnection
```

<a id="interface-newShape"></a>

**`newShape`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function newShape(kind: ShapeKind, box: Pick<CanvasShape, "x" | "y" | "width" | "height">, color: DiagramColor): CanvasShape
```

<a id="interface-useDiagram"></a>

**`useDiagram`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:69-270` · function · ×1 files · ×1 uses

```ts
export function useDiagram({ liveRef, containerRef, screenToCanvas, beginDrag, commit, applyChange, snapshotOnce, snapshotUnlessOpen, endGesture, addText, isOwnTarget }: DiagramOptions)
```
