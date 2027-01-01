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
- [`src/frontend/components/ui/snap-view/Ledge.tsx`](../components/ui/snap-view/Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](../components/ui/snap-view/SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/workbench/JoinedHalves.tsx`](../features/workbench/JoinedHalves.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`capturePointerDrag`](#interface-capturePointerDrag) | function | ×8 | ×12 | Captures the pointer on `handle`, also over embedded pages, and reports its moves until release, cancel or lost… | `src/frontend/lib/pointer.ts:11-41` |
| [`trackPointer`](#interface-trackPointer) | function | ×4 | ×4 | Follows the pointer until it lifts or is cancelled, then runs `end`. The returned function ends it early, as a cancel. | `src/frontend/lib/pointer.ts:44-60` |

<a id="interface-capturePointerDrag"></a>

**`capturePointerDrag`** · `src/frontend/lib/pointer.ts:11-41` · function · ×8 files · ×12 uses

```ts
export function capturePointerDrag(
  handle: HTMLElement,
  pointerId: number,
  { onMove, onEnd, pageCursor }: { onMove: (event: PointerEvent) => void; onEnd?: () => void; pageCursor?: string },
): () => void
```

Captures the pointer on `handle`, also over embedded pages, and reports its moves until release, cancel or lost capture, then runs `onEnd` once.

- `pageCursor` shows on the whole page while dragging, which then selects no text
- The returned function stops the drag without calling `onEnd`

<a id="interface-trackPointer"></a>

**`trackPointer`** · `src/frontend/lib/pointer.ts:44-60` · function · ×4 files · ×4 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer until it lifts or is cancelled, then runs `end`. The returned function ends it early, as a cancel.
