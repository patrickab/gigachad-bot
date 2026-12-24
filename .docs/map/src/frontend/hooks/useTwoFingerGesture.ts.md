# `src/frontend/hooks/useTwoFingerGesture.ts`

React hook for two-finger pinch zoom and pan, shared by the drawing canvas, diagrams, plots and the phone's PDF view

It measures two touches and hands the caller a zoom ratio and the start and current centre; the caller moves its own camera from a snapshot taken when the second finger landed. Touch is ignored near pen use, so a resting palm does not move the canvas.

Provides:
- Frames computed from the gesture's start, so the caller applies them to its snapshot and not cumulatively
- Palm rejection while a pen touches and for 700 ms after its last event, hover included

Invariants:
- It only observes: it never stops or prevents events, so one-finger interaction underneath keeps working

Facts:
- It uses pointer events, not touch events, because some Linux browsers never deliver touch events
- A pen hover without buttons clears the contact flag, so a missed pen release cannot disable touch for good
- Pen events are caught in the capture phase, so stopped propagation elsewhere cannot hide them
- Moves and releases are heard on the window, so the gesture survives fingers leaving the element

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](../components/content/PlotElement.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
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
