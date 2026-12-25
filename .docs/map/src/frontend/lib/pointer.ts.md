# `src/frontend/lib/pointer.ts`

Helpers that follow a pointer drag until release, on a drag handle or on the whole window

Provides:
- Drags captured on a handle that survive crossing an iframe, which would otherwise swallow the moves and the release
- Window-wide tracking that reports whether it ended by release or cancel

Invariants:
- The end callback runs at most once, although a release also fires a lost capture

Facts:
- Stopping early differs: the captured drag then skips its end callback, while window tracking calls it as cancelled
- A page cursor also locks text selection, and both are cleared to empty afterwards instead of restored to an earlier value

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/ui/SidePanel.tsx`](../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/columnResize.tsx`](../components/ui/columnResize.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](../components/ui/snap-view/SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`capturePointerDrag`](#interface-capturePointerDrag) | function | ×6 | ×9 | Captures the pointer on `handle` and reports its moves until release, cancel or lost capture, then runs `onEnd` once. | `src/frontend/lib/pointer.ts:13-43` |
| [`trackPointer`](#interface-trackPointer) | function | ×3 | ×3 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… | `src/frontend/lib/pointer.ts:46-62` |

<a id="interface-capturePointerDrag"></a>

**`capturePointerDrag`** · `src/frontend/lib/pointer.ts:13-43` · function · ×6 files · ×9 uses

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

**`trackPointer`** · `src/frontend/lib/pointer.ts:46-62` · function · ×3 files · ×3 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel.
