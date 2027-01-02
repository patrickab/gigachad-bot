# `src/frontend/features/mobile/canvas`

Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom.

Editing a canvas stays on the desktop; the phone shows it as it is now. `useCanvasDocument.ts` keeps a stored canvas current through the same live-sync hook as the desktop's canvas editor, so changes from other devices appear live, while a canvas kept as a file on disk is read once, without updates. `CanvasViewer.tsx` fits the canvas to the screen once and moves it by a transform only, following the touch gestures of `useTouchCamera.ts`, which also moves the phone's architecture diagrams. Files embedded in a canvas as windows show as tiles that open the phone's own page for that file.

## Boundaries

- The phone sends no canvas edits: it never calls the sync hook's `replace`, which is what queues a change (useCanvasDocument.ts)
- Live sync of a stored canvas lies in `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`, so a change there reaches the phone too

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
| [`useCanvasDocument.ts`](canvas/useCanvasDocument.ts.md) | Loads a canvas for the phone's read-only viewer, following other devices' edits where the canvas is stored. |
| [`useTouchCamera.ts`](canvas/useTouchCamera.ts.md)       | Pans and zooms the camera of a read-only phone surface by touch, leaving taps to what lies on it. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/editor/canvas/`](../editor/canvas.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/m/canvas/`](../../app/m/canvas.md)
- [`src/frontend/app/m/canvases/`](../../app/m/canvases.md)
- [`src/frontend/features/mobile/files/`](files.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasList`](canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:23-36` |
| [`CanvasLoad`](canvas/useCanvasDocument.ts.md#interface-CanvasLoad) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:11-17` |
| [`CanvasViewer`](canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:73-103` |
| [`canvasName`](canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:18-21` |
| [`isDiskCanvas`](canvas/useCanvasDocument.ts.md#interface-isDiskCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` |
| [`useDiskCanvas`](canvas/useCanvasDocument.ts.md#interface-useDiskCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:28-47` |
| [`useStoredCanvas`](canvas/useCanvasDocument.ts.md#interface-useStoredCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:23-26` |
| [`useTouchCamera`](canvas/useTouchCamera.ts.md#interface-useTouchCamera) | function | ×1 | ×1 | Answers the event handlers of the surface in `surfaceRef`. | `src/frontend/features/mobile/canvas/useTouchCamera.ts:21-79` |

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:23-36` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

**`CanvasLoad`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:11-17` · interface · ×1 files · ×1 uses

```ts
export interface CanvasLoad
```

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:73-103` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument })
```

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:18-21` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

**`isDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function isDiskCanvas(canvasKey: string): boolean
```

**`useDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:28-47` · function · ×1 files · ×1 uses

```ts
export function useDiskCanvas(path: string): CanvasLoad
```

**`useStoredCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:23-26` · function · ×1 files · ×1 uses

```ts
export function useStoredCanvas(canvasKey: string): CanvasLoad
```

**`useTouchCamera`** · `src/frontend/features/mobile/canvas/useTouchCamera.ts:21-79` · function · ×1 files · ×1 uses

```ts
export function useTouchCamera(surfaceRef: RefObject<HTMLElement | null>, { camera, setCamera, clampScale }: TouchCameraOptions)
```

Answers the event handlers of the surface in `surfaceRef`.
