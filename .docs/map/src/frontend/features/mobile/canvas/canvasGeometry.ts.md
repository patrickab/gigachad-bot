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
| [`Camera`](#interface-Camera) | interface | ×1 | ×2 | Screen position of canvas point (px, py): (px * scale + x, py * scale + y). | `src/frontend/features/mobile/canvas/canvasGeometry.ts:8` |
| [`attachmentHeight`](#interface-attachmentHeight) | function | ×1 | ×1 | An attachment window's height: stored, else its kind's default size. | `src/frontend/features/mobile/canvas/canvasGeometry.ts:24-28` |
| [`contentBounds`](#interface-contentBounds) | function | ×1 | ×1 | The box around everything drawn on the canvas, null for an empty canvas. | `src/frontend/features/mobile/canvas/canvasGeometry.ts:31-40` |
| [`fitCamera`](#interface-fitCamera) | function | ×1 | ×1 | The camera that centres `bounds` on a screen of `width` x `height` px. | `src/frontend/features/mobile/canvas/canvasGeometry.ts:43-51` |
| [`pinchCamera`](#interface-pinchCamera) | function | ×1 | ×1 | Two-finger zoom about the gesture's start centre (cx, cy), following the fingers' current centre (mx, my). | `src/frontend/features/mobile/canvas/canvasGeometry.ts:54-59` |
| [`MAX_SCALE`](#interface-MAX_SCALE) | constant | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:11` |
| [`MIN_SCALE`](#interface-MIN_SCALE) | constant | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:10` |
| [`clampScale`](#interface-clampScale) | function | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:15-17` |
| [`frameHeight`](#interface-frameHeight) | function | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:19-21` |

<a id="interface-Camera"></a>

**`Camera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:8` · interface · ×1 files · ×2 uses

```ts
export interface Camera
```

Screen position of canvas point (px, py): (px * scale + x, py * scale + y).

<a id="interface-attachmentHeight"></a>

**`attachmentHeight`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:24-28` · function · ×1 files · ×1 uses

```ts
export function attachmentHeight(attachment: CanvasAttachment): number
```

An attachment window's height: stored, else its kind's default size.

<a id="interface-contentBounds"></a>

**`contentBounds`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:31-40` · function · ×1 files · ×1 uses

```ts
export function contentBounds(document: CanvasDocument): Bounds | null
```

The box around everything drawn on the canvas, null for an empty canvas.

<a id="interface-fitCamera"></a>

**`fitCamera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:43-51` · function · ×1 files · ×1 uses

```ts
export function fitCamera(bounds: Bounds | null, width: number, height: number): Camera
```

The camera that centres `bounds` on a screen of `width` x `height` px.

<a id="interface-pinchCamera"></a>

**`pinchCamera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:54-59` · function · ×1 files · ×1 uses

```ts
export function pinchCamera(start: Camera, frame: { ratio: number; cx: number; cy: number; mx: number; my: number }): Camera
```

Two-finger zoom about the gesture's start centre (cx, cy), following the fingers' current centre (mx, my).

<a id="interface-MAX_SCALE"></a>

**`MAX_SCALE`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:11` · constant · ×0 files · ×0 uses

```ts
export const MAX_SCALE
```

<a id="interface-MIN_SCALE"></a>

**`MIN_SCALE`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:10` · constant · ×0 files · ×0 uses

```ts
export const MIN_SCALE
```

<a id="interface-clampScale"></a>

**`clampScale`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:15-17` · function · ×0 files · ×0 uses

```ts
export function clampScale(scale: number): number
```

<a id="interface-frameHeight"></a>

**`frameHeight`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:19-21` · function · ×0 files · ×0 uses

```ts
export function frameHeight(frame: CanvasFrame): number
```
