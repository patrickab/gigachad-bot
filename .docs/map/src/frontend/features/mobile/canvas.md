# `src/frontend/features/mobile/canvas`

Drawing canvases on the phone: a list of canvases, without archived projects, and a read-only viewer with pan and zoom.

Editing a canvas stays on the desktop; the phone shows it as it is now. `useCanvasDocument.ts` loads a snapshot and then applies the server's stream of edits, so changes from other devices appear live; a canvas kept as a file on disk is read once, without updates. `CanvasViewer.tsx` fits the canvas to the screen once and moves it by a transform only. Files embedded in a canvas as windows show as tiles that open the phone's own page for that file.

## Boundaries

- Nothing here sends canvas edits; the loader therefore has no handling of unconfirmed changes

## Where to change

- Change what a tile for an embedded file shows or opens: `src/frontend/features/mobile/canvas/CanvasViewer.tsx`
- Change the first fit or the zoom of the viewer: `src/frontend/features/mobile/canvas/canvasGeometry.ts`

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                     | Description |
| -------------------------------------------------------- | --- |
| [`CanvasList.tsx`](canvas/CanvasList.tsx.md)             | The phone's list of canvases, the global ones first and then each project's. |
| [`CanvasViewer.tsx`](canvas/CanvasViewer.tsx.md)         | Shows a whole canvas read-only on the phone, moved with one finger and zoomed with two. |
| [`canvasGeometry.ts`](canvas/canvasGeometry.ts.md)       | Geometry of the phone's canvas viewer: how large things are and how the canvas maps onto the screen. |
| [`useCanvasDocument.ts`](canvas/useCanvasDocument.ts.md) | Loads a canvas for the phone's viewer and applies other devices' edits to it live. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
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
| [`CanvasList`](canvas/CanvasList.tsx.md#interface-CanvasList) | function | ×1 | ×1 | Every global and project canvas, grouped by project. | `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` |
| [`CanvasViewer`](canvas/CanvasViewer.tsx.md#interface-CanvasViewer) | function | ×1 | ×1 | One canvas, read-only, fitted to the screen on first show. | `src/frontend/features/mobile/canvas/CanvasViewer.tsx:51-129` |
| [`canvasName`](canvas/CanvasList.tsx.md#interface-canvasName) | function | ×1 | ×1 | A canvas's name as listed: its display name without the `.canvas` extension. | `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` |
| [`isCanvasPath`](canvas/CanvasList.tsx.md#interface-isCanvasPath) | function | ×1 | ×2 |  | `src/frontend/features/mobile/canvas/CanvasList.tsx:20-22` |
| [`useCanvasDocument`](canvas/useCanvasDocument.ts.md#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` |

**`CanvasList`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:31-44` · function · ×1 files · ×1 uses

```tsx
export function CanvasList()
```

Every global and project canvas, grouped by project.

**`CanvasViewer`** · `src/frontend/features/mobile/canvas/CanvasViewer.tsx:51-129` · function · ×1 files · ×1 uses

```tsx
export function CanvasViewer({ document }: { document: CanvasDocument })
```

One canvas, read-only, fitted to the screen on first show.

**`canvasName`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:25-28` · function · ×1 files · ×1 uses

```tsx
export function canvasName(nameOrPath: string): string
```

A canvas's name as listed: its display name without the `.canvas` extension.

**`isCanvasPath`** · `src/frontend/features/mobile/canvas/CanvasList.tsx:20-22` · function · ×1 files · ×2 uses

```tsx
export function isCanvasPath(path: string): boolean
```

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.
