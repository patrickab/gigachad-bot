# `src/frontend/features/mobile/canvas/useCanvasDocument.ts`

Loads a canvas for the phone's read-only viewer, following other devices' edits where the canvas is stored.

A stored canvas and a canvas file on disk load differently, so there is one hook for each and the page picks by the key. The stored one takes the desktop editor's sync hook and never edits.

Consumes:
- For stored canvases the canvas editor's sync hook: snapshot, live edits, resync and retries
- For canvases on disk the file's text

Provides:
- The current canvas document, a load error and a retry, in the same shape from both hooks
- The test that tells a disk key, which starts with `/`, from a stored one
- A load error only while there is no document to show: a later failure leaves the canvas standing

Invariants:
- Mount it once per key: the disk hook keeps showing the old document after a changed key until the new one loads
- It never calls the sync hook's replace, so nothing is sent from the phone

Facts:
- A disk canvas is read once, without live updates; a file that is no valid canvas is a load error

## Directory

- [`src/frontend/features/mobile/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../../editor/canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../../app/m/canvas/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasLoad`](#interface-CanvasLoad) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:11-17` |
| [`isDiskCanvas`](#interface-isDiskCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` |
| [`useDiskCanvas`](#interface-useDiskCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:28-47` |
| [`useStoredCanvas`](#interface-useStoredCanvas) | function | ×1 | ×1 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:23-26` |

<a id="interface-CanvasLoad"></a>

**`CanvasLoad`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:11-17` · interface · ×1 files · ×1 uses

```ts
export interface CanvasLoad
```

<a id="interface-isDiskCanvas"></a>

**`isDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` · function · ×1 files · ×1 uses

```ts
export function isDiskCanvas(canvasKey: string): boolean
```

<a id="interface-useDiskCanvas"></a>

**`useDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:28-47` · function · ×1 files · ×1 uses

```ts
export function useDiskCanvas(path: string): CanvasLoad
```

<a id="interface-useStoredCanvas"></a>

**`useStoredCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:23-26` · function · ×1 files · ×1 uses

```ts
export function useStoredCanvas(canvasKey: string): CanvasLoad
```
