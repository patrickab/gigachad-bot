# `src/frontend/features/mobile/canvas`

Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom.

Editing a canvas stays on the desktop; the phone shows it as it is now. `useCanvasDocument.ts` loads a snapshot and then applies the server's stream of edits, so changes from other devices appear live; a canvas kept as a file on disk is read once, without updates. `CanvasViewer.tsx` fits the canvas to the screen once and moves it by a transform only, following the touch gestures of `useTouchCamera.ts`, which also moves the phone's architecture diagrams. Files embedded in a canvas as windows show as tiles that open the phone's own page for that file.

## Boundaries

- Nothing here sends canvas edits; the loader therefore has no handling of unconfirmed changes

## Where to change

- Change what a tile for an embedded file shows or opens: `src/frontend/features/mobile/canvas/CanvasViewer.tsx`
- Change how one or two fingers pan and zoom, or when a tap still reaches what lies below: `src/frontend/features/mobile/canvas/useTouchCamera.ts`
- Change the viewer's first fit or its zoom limits: `src/frontend/features/mobile/canvas/canvasGeometry.ts`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`CanvasList.tsx`](canvas/CanvasList.tsx.md)             | The phone's list of canvases, the global ones first and then each project's. |
| [`CanvasViewer.tsx`](canvas/CanvasViewer.tsx.md)         | Shows a whole canvas read-only on the phone, moved with one finger and zoomed with two. |
| [`canvasGeometry.ts`](canvas/canvasGeometry.ts.md)       | Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen. |
| [`useCanvasDocument.ts`](canvas/useCanvasDocument.ts.md) | Loads a canvas for the phone's viewer and applies other devices' edits to it live. |
| [`useTouchCamera.ts`](canvas/useTouchCamera.ts.md)       | Pans and zooms the camera of a read-only phone surface by touch, leaving taps to what lies on it. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/m/canvas/`](../../app/m/canvas.md)
- [`src/frontend/app/m/canvases/`](../../app/m/canvases.md)
- [`src/frontend/features/mobile/files/`](files.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasList`](canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:26-39` |
| [`CanvasViewer`](canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:43-66` |
| [`canvasName`](canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:21-24` |
| [`isCanvasPath`](canvas/CanvasList.tsx.md#interface-isCanvasPath) | function | ×1 | ×2 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:17-19` |
| [`useCanvasDocument`](canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | The document is null until loaded; mount once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:21-62` |
| [`useTouchCamera`](canvas/useTouchCamera.ts.md#interface-useTouchCamera) | function | ×1 | ×1 | Answers the event handlers of the surface in `surfaceRef`. | `src/frontend/features/mobile/canvas/useTouchCamera.ts:21-79` |

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:26-39` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:43-66` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument })
```

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:21-24` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

**`isCanvasPath`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:17-19` · function · ×1 files · ×2 uses

```tsx
export function isCanvasPath(path: string): boolean
```

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:21-62` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

The document is null until loaded; mount once per key.

**`useTouchCamera`** · `src/frontend/features/mobile/canvas/useTouchCamera.ts:21-79` · function · ×1 files · ×1 uses

```ts
export function useTouchCamera(surfaceRef: RefObject<HTMLElement | null>, { camera, setCamera, clampScale }: TouchCameraOptions)
```

Answers the event handlers of the surface in `surfaceRef`.
