# `src/frontend/features/mobile/canvas/useCanvasDocument.ts`

Loads one canvas for the phone's read-only viewer and keeps it current while shown.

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
| [`useCanvasDocument`](#interface-useCanvasDocument) | function | ×1 | ×1 | Canvas `canvasKey` as stored now, null until loaded; mount it once per key. | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:24-62` |
| [`isDiskCanvas`](#interface-isDiskCanvas) | function | ×0 | ×0 |  | `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` |

<a id="interface-useCanvasDocument"></a>

**`useCanvasDocument`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:24-62` · function · ×1 files · ×1 uses

```ts
export function useCanvasDocument(canvasKey: string): CanvasLoad
```

Canvas `canvasKey` as stored now, null until loaded; mount it once per key.

<a id="interface-isDiskCanvas"></a>

**`isDiskCanvas`** · `src/frontend/features/mobile/canvas/useCanvasDocument.ts:19-21` · function · ×0 files · ×0 uses

```ts
export function isDiskCanvas(canvasKey: string): boolean
```
