# `src/frontend/app/m/canvas/page.tsx`

The phone page `/m/canvas` that shows one canvas full screen, read-only.
Entry: Phone canvas page `/m/canvas?key=`

Consumes:
- The `key` parameter: a stored canvas key or a path on disk

Provides:
- The canvas view with a retry when loading fails, and a way back to the canvas list

Facts:
- Reading the address parameters needs the Suspense boundary, because the page is statically exported

## Directory

- [`src/frontend/app/m/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../../../features/mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/canvas/useCanvasDocument.ts`](../../../features/mobile/canvas/useCanvasDocument.ts.md)
- [`src/frontend/features/mobile/routes.ts`](../../../features/mobile/routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../../../features/mobile/ui.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `src/frontend/app/m/canvas/page.tsx:16-22` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/m/canvas/page.tsx:16-22` · function · ×0 files · ×0 uses

```tsx
export default function MobileCanvasPage()
```
