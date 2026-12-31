# `src/frontend/features/editor/canvas/ink/recognizeShape.ts`

Tells which shape a hand-drawn outline stands for.

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/lib/diagramDrawing.ts`](../../../../lib/diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](useInkSurface.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`diagramColorOf`](#interface-diagramColorOf) | function | ×1 | ×1 | The diagram colour closest to a pen's; the default pen draws grey shapes. | `src/frontend/features/editor/canvas/ink/recognizeShape.ts:46-51` |
| [`recognizeShape`](#interface-recognizeShape) | function | ×1 | ×1 | Null for a stroke that is open, small or no simple outline. | `src/frontend/features/editor/canvas/ink/recognizeShape.ts:27-41` |

<a id="interface-diagramColorOf"></a>

**`diagramColorOf`** · `src/frontend/features/editor/canvas/ink/recognizeShape.ts:46-51` · function · ×1 files · ×1 uses

```ts
export function diagramColorOf(penColor: string): DiagramColor
```

The diagram colour closest to a pen's; the default pen draws grey shapes.

<a id="interface-recognizeShape"></a>

**`recognizeShape`** · `src/frontend/features/editor/canvas/ink/recognizeShape.ts:27-41` · function · ×1 files · ×1 uses

```ts
export function recognizeShape(points: number[][]): { kind: ShapeKind; box: Rect } | null
```

Null for a stroke that is open, small or no simple outline.
