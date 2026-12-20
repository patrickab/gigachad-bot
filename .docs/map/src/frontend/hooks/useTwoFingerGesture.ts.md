# `src/frontend/hooks/useTwoFingerGesture.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceCamera.ts`](../features/editor/architecture/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../features/mobile/files/PdfFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTwoFingerGesture`](#interface-useTwoFingerGesture) | function | ×5 | ×5 | Two-finger pinch-zoom + pan, the one touch behaviour shared by every canvas. Pointer events, not TouchEvents: some… | `src/frontend/hooks/useTwoFingerGesture.ts:22-93` |

<a id="interface-useTwoFingerGesture"></a>

**`useTwoFingerGesture`** · `src/frontend/hooks/useTwoFingerGesture.ts:22-93` · function · ×5 files · ×5 uses

```ts
export function useTwoFingerGesture<S>(ref: RefObject<HTMLElement | null>, options: TwoFingerOptions<S>)
```

Two-finger pinch-zoom + pan, the one touch behaviour shared by every canvas.
Pointer events, not TouchEvents: some Linux browsers (Firefox) never deliver
TouchEvents though touch pointer events fire fine. Observe-only, so one-finger
interaction underneath is untouched.
