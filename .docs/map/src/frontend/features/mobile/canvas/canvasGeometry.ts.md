# `src/frontend/features/mobile/canvas/canvasGeometry.ts`

Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen.

Consumes:
- Default window sizes per attachment kind, shared with the desktop canvas

Provides:
- A camera that fits all content on screen, and the scale limits every zoom of the viewer is held to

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
- [`src/frontend/lib/domain/viewport.ts`](../../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)

## Imported by

- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](CanvasViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachmentHeight`](#interface-attachmentHeight) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:21-25` |
| [`clampScale`](#interface-clampScale) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:12-14` |
| [`contentBounds`](#interface-contentBounds) | function | ×1 | ×1 | Null for an empty canvas. | `src/frontend/features/mobile/canvas/canvasGeometry.ts:28-37` |
| [`fitCamera`](#interface-fitCamera) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:39-47` |
| [`MAX_SCALE`](#interface-MAX_SCALE) | constant | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:8` |
| [`MIN_SCALE`](#interface-MIN_SCALE) | constant | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/canvasGeometry.ts:7` |
| [`frameHeight`](#interface-frameHeight) | function | ×0 | ×0 | Image frames store no height: their bounds assume the fallback aspect | `src/frontend/features/mobile/canvas/canvasGeometry.ts:17-19` |

<a id="interface-attachmentHeight"></a>

**`attachmentHeight`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:21-25` · function · ×1 files · ×1 uses

```ts
export function attachmentHeight(attachment: CanvasAttachment): number
```

<a id="interface-clampScale"></a>

**`clampScale`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:12-14` · function · ×1 files · ×1 uses

```ts
export function clampScale(scale: number): number
```

<a id="interface-contentBounds"></a>

**`contentBounds`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:28-37` · function · ×1 files · ×1 uses

```ts
export function contentBounds(document: CanvasDocument): Bounds | null
```

Null for an empty canvas.

<a id="interface-fitCamera"></a>

**`fitCamera`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:39-47` · function · ×1 files · ×1 uses

```ts
export function fitCamera(bounds: Bounds | null, width: number, height: number): OffsetCamera
```

<a id="interface-MAX_SCALE"></a>

**`MAX_SCALE`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:8` · constant · ×0 files · ×0 uses

```ts
export const MAX_SCALE
```

<a id="interface-MIN_SCALE"></a>

**`MIN_SCALE`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:7` · constant · ×0 files · ×0 uses

```ts
export const MIN_SCALE
```

<a id="interface-frameHeight"></a>

**`frameHeight`** · `src/frontend/features/mobile/canvas/canvasGeometry.ts:17-19` · function · ×0 files · ×0 uses

```ts
export function frameHeight(frame: CanvasFrame): number
```

Image frames store no height: their bounds assume the fallback aspect
