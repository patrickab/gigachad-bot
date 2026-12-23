# `src/frontend/lib/pointer.ts`

Pointer drag helpers: following the pointer on window, and capturing it on a drag handle.

trackPointer follows a drag on window without capture (architecture editor). capturePointerDrag captures the pointer on a resize handle so the drag survives crossing an iframe; the sidebar edge and scroll thumb, the factory board's column gap and the workbench page handles use it.

Consumes:
- window and element pointer events
- document.body style for the optional page cursor

Provides:
- trackPointer(move, end(cancelled)): () => void, the returned function ends as a cancel and runs end
- capturePointerDrag(handle, pointerId, { onMove, onEnd?, pageCursor? }): () => void, the returned function stops early without onEnd

Invariants:
- capturePointerDrag ends once on the first of pointerup, pointercancel or lostpointercapture; a release followed by lost capture runs onEnd once
- With pageCursor the body cursor and user-select lock are set at start and cleared on any end, including the early stop
- trackPointer's end runs once

Facts:
- Callers call preventDefault and check the button themselves; capturePointerDrag only captures and listens
- Tested in lib/__tests__/pointer.test.ts

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/ui/SidePanel.tsx`](../components/ui/SidePanel.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`capturePointerDrag`](#interface-capturePointerDrag) | function | ×3 | ×4 | Captures the pointer on `handle` and reports its moves until release, cancel or lost capture, then runs `onEnd` once. | `src/frontend/lib/pointer.ts:13-41` |
| [`trackPointer`](#interface-trackPointer) | function | ×2 | ×2 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… | `src/frontend/lib/pointer.ts:44-60` |

<a id="interface-capturePointerDrag"></a>

**`capturePointerDrag`** · `src/frontend/lib/pointer.ts:13-41` · function · ×3 files · ×4 uses

```ts
export function capturePointerDrag(
  handle: HTMLElement,
  pointerId: number,
  { onMove, onEnd, pageCursor }: { onMove: (event: PointerEvent) => void; onEnd?: () => void; pageCursor?: string },
): () => void
```

Captures the pointer on `handle` and reports its moves until release, cancel or lost capture, then runs `onEnd` once.

- `pageCursor` shows that cursor on the whole page and locks text selection while dragging; without it the page stays untouched
- The returned function stops the drag early (e.g. on unmount) without calling `onEnd`

<a id="interface-trackPointer"></a>

**`trackPointer`** · `src/frontend/lib/pointer.ts:44-60` · function · ×2 files · ×2 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel.
