# `src/frontend/lib/diagramDrawing.ts`

Draws the shapes and connections of a canvas diagram as plain paths and text lines, for the screen and for exports…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](domain/diagramGeometry.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramCard.tsx`](../components/diagram/DiagramCard.tsx.md)
- [`src/frontend/components/diagram/DiagramShapes.tsx`](../components/diagram/DiagramShapes.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../features/editor/canvas/camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`](../features/editor/canvas/diagram/DiagramLayer.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../features/editor/canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/recognizeShape.ts`](../features/editor/canvas/ink/recognizeShape.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](../features/editor/canvas/selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/canvasSelection.ts`](../features/editor/canvas/selection/canvasSelection.ts.md)
- [`src/frontend/lib/canvasExport.ts`](canvasExport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`diagramFontSize`](#interface-diagramFontSize) | function | ×3 | ×4 |  | `src/frontend/lib/diagramDrawing.ts:209-211` |
| [`drawnConnection`](#interface-drawnConnection) | function | ×3 | ×3 |  | `src/frontend/lib/diagramDrawing.ts:177-180` |
| [`layoutShapeText`](#interface-layoutShapeText) | function | ×3 | ×3 | `measure` gives a text's width at `diagramFontSize`. | `src/frontend/lib/diagramDrawing.ts:246-250` |
| [`shapeOutline`](#interface-shapeOutline) | function | ×3 | ×3 |  | `src/frontend/lib/diagramDrawing.ts:111-113` |
| [`DIAGRAM_COLORS_ON_WHITE`](#interface-DIAGRAM_COLORS_ON_WHITE) | constant | ×2 | ×3 | The hues on white, for exports. On screen `--diagram-&lt;color>` follows the theme. | `src/frontend/lib/diagramDrawing.ts:22-24` |
| [`DrawnPath`](#interface-DrawnPath) | interface | ×2 | ×2 | One path to paint. "paper" is the canvas's own colour, "hue" that of the shape or connection. | `src/frontend/lib/diagramDrawing.ts:7-13` |
| [`diagramFontFamily`](#interface-diagramFontFamily) | function | ×2 | ×3 | As a CSS value. | `src/frontend/lib/diagramDrawing.ts:214-216` |
| [`diagramTextMeasure`](#interface-diagramTextMeasure) | function | ×2 | ×2 | Gives a text's width at `diagramFontSize`. | `src/frontend/lib/diagramDrawing.ts:229-234` |
| [`drawnShape`](#interface-drawnShape) | function | ×2 | ×2 |  | `src/frontend/lib/diagramDrawing.ts:161-175` |
| [`labelGap`](#interface-labelGap) | function | ×2 | ×2 | The gap a connection's line leaves for its label. | `src/frontend/lib/diagramDrawing.ts:185-189` |
| [`outlinePoints`](#interface-outlinePoints) | function | ×2 | ×2 | The closed outline of `shape` as [x, y] points, joined by straight segments. | `src/frontend/lib/diagramDrawing.ts:118-128` |
| [`fittingHeight`](#interface-fittingHeight) | function | ×1 | ×1 | The height `shape` needs to hold its text. | `src/frontend/lib/diagramDrawing.ts:239-243` |
| [`resolvedFont`](#interface-resolvedFont) | function | ×1 | ×3 | As a value for a drawing context, which resolves no CSS variables. | `src/frontend/lib/diagramDrawing.ts:219-224` |
| [`shapeTextBox`](#interface-shapeTextBox) | function | ×1 | ×1 | The box around a shape's text, null without one. | `src/frontend/lib/diagramDrawing.ts:253-259` |
| [`sketchedFrame`](#interface-sketchedFrame) | function | ×1 | ×1 | The outline of a `width` x `height` card traced twice by hand, always the same for the same `id`. | `src/frontend/lib/diagramDrawing.ts:87-91` |
| [`wrapText`](#interface-wrapText) | function | ×1 | ×1 | `text` broken into lines of at most `maxWidth`; a longer word keeps its own line. | `src/frontend/lib/diagramDrawing.ts:192-207` |
| [`TextLayout`](#interface-TextLayout) | interface | ×0 | ×0 |  | `src/frontend/lib/diagramDrawing.ts:15-19` |

<a id="interface-diagramFontSize"></a>

**`diagramFontSize`** · `src/frontend/lib/diagramDrawing.ts:209-211` · function · ×3 files · ×4 uses

```ts
export function diagramFontSize(look: DiagramLook): number
```

<a id="interface-drawnConnection"></a>

**`drawnConnection`** · `src/frontend/lib/diagramDrawing.ts:177-180` · function · ×3 files · ×3 uses

```ts
export function drawnConnection({ path, tip, behindTip }: ConnectionLine, isDashed: boolean): DrawnPath[]
```

<a id="interface-layoutShapeText"></a>

**`layoutShapeText`** · `src/frontend/lib/diagramDrawing.ts:246-250` · function · ×3 files · ×3 uses

```ts
export function layoutShapeText(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): TextLayout
```

`measure` gives a text's width at `diagramFontSize`.

<a id="interface-shapeOutline"></a>

**`shapeOutline`** · `src/frontend/lib/diagramDrawing.ts:111-113` · function · ×3 files · ×3 uses

```ts
export function shapeOutline(shape: CanvasShape, wobble: () => number = NO_WOBBLE): string
```

<a id="interface-DIAGRAM_COLORS_ON_WHITE"></a>

**`DIAGRAM_COLORS_ON_WHITE`** · `src/frontend/lib/diagramDrawing.ts:22-24` · constant · ×2 files · ×3 uses

```ts
export const DIAGRAM_COLORS_ON_WHITE: Record<DiagramColor, string>
```

The hues on white, for exports. On screen `--diagram-<color>` follows the theme.

<a id="interface-DrawnPath"></a>

**`DrawnPath`** · `src/frontend/lib/diagramDrawing.ts:7-13` · interface · ×2 files · ×2 uses

```ts
export interface DrawnPath
```

One path to paint. "paper" is the canvas's own colour, "hue" that of the shape or connection.

<a id="interface-diagramFontFamily"></a>

**`diagramFontFamily`** · `src/frontend/lib/diagramDrawing.ts:214-216` · function · ×2 files · ×3 uses

```ts
export function diagramFontFamily(look: DiagramLook): string
```

As a CSS value.

<a id="interface-diagramTextMeasure"></a>

**`diagramTextMeasure`** · `src/frontend/lib/diagramDrawing.ts:229-234` · function · ×2 files · ×2 uses

```ts
export function diagramTextMeasure(look: DiagramLook): (text: string) => number
```

Gives a text's width at `diagramFontSize`.

<a id="interface-drawnShape"></a>

**`drawnShape`** · `src/frontend/lib/diagramDrawing.ts:161-175` · function · ×2 files · ×2 uses

```ts
export function drawnShape(shape: CanvasShape, look: DiagramLook): DrawnPath[]
```

<a id="interface-labelGap"></a>

**`labelGap`** · `src/frontend/lib/diagramDrawing.ts:185-189` · function · ×2 files · ×2 uses

```ts
export function labelGap(label: string, { x, y }: Point, look: DiagramLook, measure: (text: string) => number): Rect
```

The gap a connection's line leaves for its label.

<a id="interface-outlinePoints"></a>

**`outlinePoints`** · `src/frontend/lib/diagramDrawing.ts:118-128` · function · ×2 files · ×2 uses

```ts
export function outlinePoints(shape: CanvasShape): number[][]
```

The closed outline of `shape` as [x, y] points, joined by straight segments.

<a id="interface-fittingHeight"></a>

**`fittingHeight`** · `src/frontend/lib/diagramDrawing.ts:239-243` · function · ×1 files · ×1 uses

```ts
export function fittingHeight(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): number
```

The height `shape` needs to hold its text.

<a id="interface-resolvedFont"></a>

**`resolvedFont`** · `src/frontend/lib/diagramDrawing.ts:219-224` · function · ×1 files · ×3 uses

```ts
export function resolvedFont(look: DiagramLook, fontSize = FONT_SIZE[look]): string
```

As a value for a drawing context, which resolves no CSS variables.

<a id="interface-shapeTextBox"></a>

**`shapeTextBox`** · `src/frontend/lib/diagramDrawing.ts:253-259` · function · ×1 files · ×1 uses

```ts
export function shapeTextBox(shape: CanvasShape, look: DiagramLook, measure: (text: string) => number): Rect | null
```

The box around a shape's text, null without one.

<a id="interface-sketchedFrame"></a>

**`sketchedFrame`** · `src/frontend/lib/diagramDrawing.ts:87-91` · function · ×1 files · ×1 uses

```ts
export function sketchedFrame(id: string, width: number, height: number): string[]
```

The outline of a `width` x `height` card traced twice by hand, always the same for the same `id`.

<a id="interface-wrapText"></a>

**`wrapText`** · `src/frontend/lib/diagramDrawing.ts:192-207` · function · ×1 files · ×1 uses

```ts
export function wrapText(text: string, maxWidth: number, measure: (text: string) => number): string[]
```

`text` broken into lines of at most `maxWidth`; a longer word keeps its own line.

<a id="interface-TextLayout"></a>

**`TextLayout`** · `src/frontend/lib/diagramDrawing.ts:15-19` · interface · ×0 files · ×0 uses

```ts
export interface TextLayout
```
