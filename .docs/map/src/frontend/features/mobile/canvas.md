# `src/frontend/features/mobile/canvas`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`CanvasList.tsx`](canvas/CanvasList.tsx.md)             | The phone's canvas channel list (`/m/canvases`): the global canvases, then each project's, grouped by project. |
| [`CanvasViewer.tsx`](canvas/CanvasViewer.tsx.md)         | The phone's read-only canvas (`/m/canvas`): the whole document full screen, panned with one finger, zoomed with two. |
| [`canvasGeometry.ts`](canvas/canvasGeometry.ts.md)       | Geometry of the phone's canvas viewer: window sizes, the content's bounds and the camera that maps canvas to screen. |
| [`useCanvasDocument.ts`](canvas/useCanvasDocument.ts.md) | Loads one canvas for the phone's read-only viewer and keeps it current while shown. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/canvas/`](../../app/m/canvas.md)
- [`src/frontend/app/m/canvases/`](../../app/m/canvases.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasList`](canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:30-41` |
| [`CanvasViewer`](canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 | One canvas, read-only, fitted to the screen on first show. | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:47-125` |
| [`canvasName`](canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:24-27` |
| [`useCanvasDocument`](canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:27-65` |

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:30-41` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:47-125` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ document }: { document: CanvasDocument })
```

One canvas, read-only, fitted to the screen on first show.

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:27-65` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.
