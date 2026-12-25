# `src/frontend/features/mobile/canvas/useCanvasDocument.ts`

Loads a canvas for the phone's viewer and applies other devices' edits to it live.

Consumes:
- For stored canvases a snapshot with its revision and the stream of edits after it
- For canvases on disk the file's text

Provides:
- The current canvas document, a load error and a retry
- A fresh snapshot and stream when the stream asks for a resync

Invariants:
- The edit stream starts at the snapshot's revision, which leaves no gap between the two
- It never sends edits, which is why the desktop's handling of unconfirmed changes is absent
- Mount it once per canvas: a changed key keeps showing the old document until the new one loads

Facts:
- A key starting with `/` is a disk canvas: read once, without live updates; one that is no valid canvas is a load error

## Directory

- [`src/frontend/features/mobile/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../../app/m/canvas/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasDocument`](#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` |
| [`isDiskCanvas`](#interface-isDiskCanvas) | function | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:20-22` |

<a id="interface-useCanvasDocument"></a>

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:25-66` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.

<a id="interface-isDiskCanvas"></a>

**`isDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:20-22` · function · ×0 files · ×0 uses

```ts
export function isDiskCanvas(canvasKey: string): boolean
```
