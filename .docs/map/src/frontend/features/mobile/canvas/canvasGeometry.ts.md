# `src/frontend/features/mobile/canvas/canvasGeometry.ts`

Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen.

Consumes:
- Default window sizes per attachment kind, shared with the desktop canvas

Provides:
- A camera that fits all content on screen, and one that follows a two-finger pinch

Invariants:
- Screen position is canvas position times scale plus the camera offset

Facts:
- Image frames store no height, so the content bounds use a fallback aspect and can differ from the rendered image
- A small canvas is enlarged to at most 1.5 when fitted

## Directory

- [`src/frontend/features/mobile/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](CanvasViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Camera`](#interface-Camera) | interface | ×1 | ×2 | Screen position of canvas point (px, py): (px * scale + x, py * scale + y). | `src/frontend/features/mobile/canvas/canvasGeometry.ts:7` |
| [`attachmentHeight`](#interface-attachmentHeight) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:23-27` |
| [`contentBounds`](#interface-contentBounds) | function | ×1 | ×1 | Null for an empty canvas. | `src/frontend/features/mobile/canvas/canvasGeometry.ts:30-39` |
| [`fitCamera`](#interface-fitCamera) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:41-49` |
| [`pinchCamera`](#interface-pinchCamera) | function | ×1 | ×1 | Zooms about the gesture's start centre (cx, cy), following the fingers' current centre (mx, my). | `src/frontend/features/mobile/canvas/canvasGeometry.ts:52-57` |
| [`MAX_SCALE`](#interface-MAX_SCALE) | constant | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:10` |
| [`MIN_SCALE`](#interface-MIN_SCALE) | constant | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:9` |
| [`clampScale`](#interface-clampScale) | function | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:14-16` |
| [`frameHeight`](#interface-frameHeight) | function | ×0 | ×0 | Image frames store no height: their bounds assume the fallback aspect | `src/frontend/features/mobile/canvas/canvasGeometry.ts:19-21` |

<a id="interface-Camera"></a>

**`Camera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:7` · interface · ×1 files · ×2 uses

```ts
export interface Camera
```

Screen position of canvas point (px, py): (px * scale + x, py * scale + y).

<a id="interface-attachmentHeight"></a>

**`attachmentHeight`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:23-27` · function · ×1 files · ×1 uses

```ts
export function attachmentHeight(attachment: CanvasAttachment): number
```

<a id="interface-contentBounds"></a>

**`contentBounds`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:30-39` · function · ×1 files · ×1 uses

```ts
export function contentBounds(document: CanvasDocument): Bounds | null
```

Null for an empty canvas.

<a id="interface-fitCamera"></a>

**`fitCamera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:41-49` · function · ×1 files · ×1 uses

```ts
export function fitCamera(bounds: Bounds | null, width: number, height: number): Camera
```

<a id="interface-pinchCamera"></a>

**`pinchCamera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:52-57` · function · ×1 files · ×1 uses

```ts
export function pinchCamera(start: Camera, frame: { ratio: number; cx: number; cy: number; mx: number; my: number }): Camera
```

Zooms about the gesture's start centre (cx, cy), following the fingers' current centre (mx, my).

<a id="interface-MAX_SCALE"></a>

**`MAX_SCALE`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:10` · constant · ×0 files · ×0 uses

```ts
export const MAX_SCALE
```

<a id="interface-MIN_SCALE"></a>

**`MIN_SCALE`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:9` · constant · ×0 files · ×0 uses

```ts
export const MIN_SCALE
```

<a id="interface-clampScale"></a>

**`clampScale`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:14-16` · function · ×0 files · ×0 uses

```ts
export function clampScale(scale: number): number
```

<a id="interface-frameHeight"></a>

**`frameHeight`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:19-21` · function · ×0 files · ×0 uses

```ts
export function frameHeight(frame: CanvasFrame): number
```

Image frames store no height: their bounds assume the fallback aspect
