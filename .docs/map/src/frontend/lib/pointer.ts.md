# `src/frontend/lib/pointer.ts`

Tracks one pointer drag on window until it lifts or is cancelled, with an early-cancel function.

trackPointer(move | null, end(cancelled)) adds window listeners for pointermove, pointerup and pointercancel and removes them on the first end; the returned function ends the drag as a cancel. It does no pointer capture.

Consumes:
- window pointer events

Provides:
- trackPointer(move, end): () => void

Invariants:
- end runs once: later pointerup/cancel or early cancel are ignored after the first

Facts:
- Importers: features/editor/architecture/ArchitectureEdge.tsx and features/editor/architecture/useSurfaceDrawing.ts only
- SidePanel, FactoryBoard, WorkbenchSplit and columnResize hand-write their own drags instead

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../features/editor/architecture/useSurfaceDrawing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`trackPointer`](#interface-trackPointer) | function | ×2 | ×2 | Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the… | `src/frontend/lib/pointer.ts:2-18` |

<a id="interface-trackPointer"></a>

**`trackPointer`** · `src/frontend/lib/pointer.ts:2-18` · function · ×2 files · ×2 uses

```ts
export function trackPointer(move: ((event: PointerEvent) => void) | null, end: (cancelled: boolean) => void): () => void
```

Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the tracking early, as a cancel.
